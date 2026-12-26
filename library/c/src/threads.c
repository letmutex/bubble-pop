#include "internal.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef CRITICAL_SECTION mutex;
typedef CONDITION_VARIABLE cond;
typedef HANDLE thread;
#define LOCK EnterCriticalSection
#define UNLOCK LeaveCriticalSection
#define WAIT(c, m) SleepConditionVariableCS(c, m, INFINITE)
#define WAKE WakeAllConditionVariable
#define ENTRY DWORD WINAPI
#else
#include <pthread.h>
typedef pthread_mutex_t mutex;
typedef pthread_cond_t cond;
typedef pthread_t thread;
#define LOCK pthread_mutex_lock
#define UNLOCK pthread_mutex_unlock
#define WAIT pthread_cond_wait
#define WAKE pthread_cond_broadcast
#define ENTRY void *
#endif

typedef struct {
    pool *p;
    int id;
    thread handle;
} worker;

struct pool {
    mutex lock;
    cond start;
    cond done;
    unsigned generation;
    int count;
    int pending;
    int stop;
    worker workers[MAX_THREADS - 1];
    const op *job;
    bubble_detector *detector;
};

static void rows(pool *p, int id) {
    const op *a = p->job;
    p->detector->run(a, a->h * id / p->count, a->h * (id + 1) / p->count,
                     p->detector->scratch + id * SCRATCH);
}

static ENTRY work(void *arg) {
    worker *w = arg;
    pool *p = w->p;
    unsigned seen = 0;
    LOCK(&p->lock);
    for (;;) {
        while (!p->stop && seen == p->generation)
            WAIT(&p->start, &p->lock);
        if (p->stop)
            break;
        seen = p->generation;
        UNLOCK(&p->lock);
        rows(p, w->id);
        LOCK(&p->lock);
        if (--p->pending == 0)
            WAKE(&p->done);
    }
    UNLOCK(&p->lock);
    return 0;
}

void bubble_pool_free(pool *p) {
    if (!p)
        return;
    LOCK(&p->lock);
    p->stop = 1;
    WAKE(&p->start);
    UNLOCK(&p->lock);
    for (int i = 0; i < p->count - 1; i++) {
#ifdef _WIN32
        WaitForSingleObject(p->workers[i].handle, INFINITE);
        CloseHandle(p->workers[i].handle);
#else
        pthread_join(p->workers[i].handle, NULL);
#endif
    }
#ifdef _WIN32
    DeleteCriticalSection(&p->lock);
#else
    pthread_cond_destroy(&p->start);
    pthread_cond_destroy(&p->done);
    pthread_mutex_destroy(&p->lock);
#endif
    free(p);
}

pool *bubble_pool_create(int threads) {
    pool *p = calloc(1, sizeof *p);
    if (!p)
        return NULL;
#ifdef _WIN32
    InitializeCriticalSection(&p->lock);
    InitializeConditionVariable(&p->start);
    InitializeConditionVariable(&p->done);
#else
    if (pthread_mutex_init(&p->lock, NULL)) {
        free(p);
        return NULL;
    }
    if (pthread_cond_init(&p->start, NULL)) {
        pthread_mutex_destroy(&p->lock);
        free(p);
        return NULL;
    }
    if (pthread_cond_init(&p->done, NULL)) {
        pthread_cond_destroy(&p->start);
        pthread_mutex_destroy(&p->lock);
        free(p);
        return NULL;
    }
#endif
    p->count = 1;
    for (int i = 1; i < threads; i++) {
        worker *w = p->workers + i - 1;
        w->id = i;
        w->p = p;
#ifdef _WIN32
        if (!(w->handle = CreateThread(NULL, 0, work, w, 0, NULL)))
#else
        if (pthread_create(&w->handle, NULL, work, w))
#endif
        {
            bubble_pool_free(p);
            return NULL;
        }
        p->count++;
    }
    return p;
}

void bubble_net_execute(bubble_detector *detector, const op *layer) {
    pool *p = detector->workers;
    if (!p || layer->h < p->count) {
        detector->run(layer, 0, layer->h, detector->scratch);
        return;
    }
    LOCK(&p->lock);
    p->job = layer;
    p->detector = detector;
    p->pending = p->count - 1;
    p->generation++;
    WAKE(&p->start);
    UNLOCK(&p->lock);
    rows(p, 0);
    LOCK(&p->lock);
    while (p->pending)
        WAIT(&p->done, &p->lock);
    UNLOCK(&p->lock);
}
