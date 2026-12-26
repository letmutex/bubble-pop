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
#include <sched.h>
#include <stdatomic.h>
typedef pthread_mutex_t mutex;
typedef pthread_cond_t cond;
typedef pthread_t thread;
#define LOCK pthread_mutex_lock
#define UNLOCK pthread_mutex_unlock
#define WAIT pthread_cond_wait
#define WAKE pthread_cond_broadcast
#define ENTRY void *
#endif

static inline void cpu_pause(void) {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

typedef struct {
    pool *p;
    int id;
    thread handle;
} worker;

struct pool {
    mutex lock;
    cond start;
    cond done;
#ifdef _WIN32
    unsigned generation;
    int pending;
    int stop;
#else
    atomic_uint generation;
    atomic_int pending;
    atomic_int next_row;
    atomic_int stop;
    atomic_int sleeping;
#endif
    int count;
    int chunk;
    worker workers[MAX_THREADS - 1];
    const op *job;
    bubble_detector *detector;
};

#ifdef _WIN32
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
#else
static void run_chunks(pool *p, int id) {
    const op *a = p->job;
    float *scratch = p->detector->scratch + id * SCRATCH;
    int h = a->h;
    int chunk = p->chunk;
    kernel run = p->detector->run;
    for (;;) {
        int first = atomic_fetch_add_explicit(&p->next_row, chunk, memory_order_relaxed);
        if (first >= h)
            break;
        int end = first + chunk;
        if (end > h)
            end = h;
        run(a, first, end, scratch);
    }
}

static ENTRY work(void *arg) {
    worker *w = arg;
    pool *p = w->p;
    unsigned seen = 0;
    for (;;) {
        int spins = 0;
        while (!atomic_load_explicit(&p->stop, memory_order_relaxed) &&
               atomic_load_explicit(&p->generation, memory_order_acquire) == seen) {
            if (++spins < 4000) {
                cpu_pause();
                continue;
            }
            LOCK(&p->lock);
            atomic_fetch_add_explicit(&p->sleeping, 1, memory_order_acq_rel);
            while (!atomic_load_explicit(&p->stop, memory_order_relaxed) &&
                   atomic_load_explicit(&p->generation, memory_order_acquire) == seen) {
                WAIT(&p->start, &p->lock);
            }
            atomic_fetch_sub_explicit(&p->sleeping, 1, memory_order_relaxed);
            UNLOCK(&p->lock);
            break;
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire))
            break;
        seen = atomic_load_explicit(&p->generation, memory_order_acquire);
        run_chunks(p, w->id);
        atomic_fetch_sub_explicit(&p->pending, 1, memory_order_release);
    }
    return 0;
}
#endif

void bubble_pool_free(pool *p) {
    if (!p)
        return;
    LOCK(&p->lock);
#ifdef _WIN32
    p->stop = 1;
#else
    atomic_store_explicit(&p->stop, 1, memory_order_release);
#endif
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
#ifdef _WIN32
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
#else
    int chunk = (layer->h + p->count * 8 - 1) / (p->count * 8);
    if (layer->type == DECODE && chunk < 16)
        chunk = 16;
    if (chunk < 1)
        chunk = 1;
    p->job = layer;
    p->detector = detector;
    p->chunk = chunk;
    atomic_store_explicit(&p->next_row, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pending, p->count - 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);
    if (atomic_load_explicit(&p->sleeping, memory_order_acquire) > 0) {
        LOCK(&p->lock);
        WAKE(&p->start);
        UNLOCK(&p->lock);
    }
    run_chunks(p, 0);
    while (atomic_load_explicit(&p->pending, memory_order_acquire) > 0)
        cpu_pause();
#endif
}
