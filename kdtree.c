/*
 * Copyright (C) 2017, Leo Ma <begeekmyfriend@gmail.com>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

#include "kdtree.h"

static inline int is_leaf(struct kdnode *node)
{
        return node->left == node->right;
}

static inline void swap(long *a, long *b)
{
        long tmp = *a;
        *a = *b;
        *b = tmp;
}

static inline double square(double d)
{
        return d * d;
}

static inline double distance(const double *c1, const double *c2, int dim)
{
        int i = 0;
        double sum = 0.0;
#if defined(__AVX2__)
        if (dim >= 4) {
                __m256d acc = _mm256_setzero_pd();
                if (dim >= 16) {
                        __m256d acc0 = _mm256_setzero_pd();
                        __m256d acc1 = _mm256_setzero_pd();
                        __m256d acc2 = _mm256_setzero_pd();
                        __m256d acc3 = _mm256_setzero_pd();
                        for (; i + 16 <= dim; i += 16) {
                                __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(c1 + i), _mm256_loadu_pd(c2 + i));
                                __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(c1 + i + 4), _mm256_loadu_pd(c2 + i + 4));
                                __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(c1 + i + 8), _mm256_loadu_pd(c2 + i + 8));
                                __m256d d3 = _mm256_sub_pd(_mm256_loadu_pd(c1 + i + 12), _mm256_loadu_pd(c2 + i + 12));
#if defined(__FMA__)
                                acc0 = _mm256_fmadd_pd(d0, d0, acc0);
                                acc1 = _mm256_fmadd_pd(d1, d1, acc1);
                                acc2 = _mm256_fmadd_pd(d2, d2, acc2);
                                acc3 = _mm256_fmadd_pd(d3, d3, acc3);
#else
                                acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
                                acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d1, d1));
                                acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(d2, d2));
                                acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(d3, d3));
#endif
                        }
                        acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
                }
                for (; i + 4 <= dim; i += 4) {
                        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(c1 + i), _mm256_loadu_pd(c2 + i));
#if defined(__FMA__)
                        acc = _mm256_fmadd_pd(d0, d0, acc);
#else
                        acc = _mm256_add_pd(acc, _mm256_mul_pd(d0, d0));
#endif
                }
                __m128d lo = _mm256_castpd256_pd128(acc);
                __m128d hi = _mm256_extractf128_pd(acc, 1);
                __m128d pair = _mm_add_pd(lo, hi);
                __m128d total = _mm_add_sd(pair, _mm_unpackhi_pd(pair, pair));
                sum = _mm_cvtsd_f64(total);
        }
#elif defined(__SSE2__)
        if (dim >= 2) {
                __m128d acc = _mm_setzero_pd();
                if (dim >= 8) {
                        __m128d acc0 = _mm_setzero_pd();
                        __m128d acc1 = _mm_setzero_pd();
                        __m128d acc2 = _mm_setzero_pd();
                        __m128d acc3 = _mm_setzero_pd();
                        for (; i + 8 <= dim; i += 8) {
                                __m128d d0 = _mm_sub_pd(_mm_loadu_pd(c1 + i), _mm_loadu_pd(c2 + i));
                                __m128d d1 = _mm_sub_pd(_mm_loadu_pd(c1 + i + 2), _mm_loadu_pd(c2 + i + 2));
                                __m128d d2 = _mm_sub_pd(_mm_loadu_pd(c1 + i + 4), _mm_loadu_pd(c2 + i + 4));
                                __m128d d3 = _mm_sub_pd(_mm_loadu_pd(c1 + i + 6), _mm_loadu_pd(c2 + i + 6));
                                acc0 = _mm_add_pd(acc0, _mm_mul_pd(d0, d0));
                                acc1 = _mm_add_pd(acc1, _mm_mul_pd(d1, d1));
                                acc2 = _mm_add_pd(acc2, _mm_mul_pd(d2, d2));
                                acc3 = _mm_add_pd(acc3, _mm_mul_pd(d3, d3));
                        }
                        acc = _mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3));
                }
                for (; i + 2 <= dim; i += 2) {
                        __m128d d0 = _mm_sub_pd(_mm_loadu_pd(c1 + i), _mm_loadu_pd(c2 + i));
                        acc = _mm_add_pd(acc, _mm_mul_pd(d0, d0));
                }
                __m128d total = _mm_add_sd(acc, _mm_unpackhi_pd(acc, acc));
                sum = _mm_cvtsd_f64(total);
        }
#else
        if (dim >= 4) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (; i + 4 <= dim; i += 4) {
                        double d0 = c1[i] - c2[i];
                        double d1 = c1[i + 1] - c2[i + 1];
                        double d2 = c1[i + 2] - c2[i + 2];
                        double d3 = c1[i + 3] - c2[i + 3];
                        s0 += d0 * d0;
                        s1 += d1 * d1;
                        s2 += d2 * d2;
                        s3 += d3 * d3;
                }
                sum = (s0 + s1) + (s2 + s3);
        }
#endif
        for (; i < dim; i++) {
                double d = c1[i] - c2[i];
                sum += d * d;
        }
        return sum;
}

static inline double knn_max(struct kdtree *tree)
{
        return tree->knn_list_head.prev->distance;
}

static inline double D(struct kdtree *tree, long index, int r)
{
        return tree->coord_table[index][r];
}

static inline int kdnode_passed(struct kdtree *tree, struct kdnode *node)
{
        return node != NULL ? tree->coord_passed[node->coord_index] : 1;
}

static inline int knn_search_on(struct kdtree *tree, int k, double value, double target)
{
        return tree->knn_num < k || square(target - value) < knn_max(tree);
}

static inline void coord_index_reset(struct kdtree *tree)
{
        long i;
        for (i = 0; i < tree->capacity; i++) {
                tree->coord_indexes[i] = i;
        }
}

static inline void coord_table_reset(struct kdtree *tree)
{
        long i;
        for (i = 0; i < tree->capacity; i++) {
                tree->coord_table[i] = tree->coords + i * tree->dim;
        }
}

static inline void coord_deleted_reset(struct kdtree *tree)
{
        memset(tree->coord_deleted, 0, tree->capacity);
}

static inline void coord_passed_reset(struct kdtree *tree)
{
        memset(tree->coord_passed, 0, tree->capacity);
}

static void coord_dump_all(struct kdtree *tree)
{
        long i, j;
        for (i = 0; i < tree->count; i++) {
                long index = tree->coord_indexes[i];
                double *coord = tree->coord_table[index];
                printf("(");
                for (j = 0; j < tree->dim; j++) {
                        if (j != tree->dim - 1) {
                                printf("%.2f,", coord[j]);
                        } else {
                                printf("%.2f)\n", coord[j]);
                        }
                }
        }
}

static void coord_dump_by_indexes(struct kdtree *tree, long low, long high, int r)
{
        long i;
        printf("r=%d:", r);
        for (i = 0; i <= high; i++) {
                if (i < low) {
                        printf("%8s", " ");
                } else {
                        long index = tree->coord_indexes[i];
                        printf("%8.2f", tree->coord_table[index][r]);
                }
        }
        printf("\n");
}

static void quicksort(struct kdtree *tree, long lo, long hi, int r)
{
        long i, j, pivot, *indexes;
        double *p;

        if (lo >= hi) {
                return;
        }

        i = lo;
        j = hi;
        indexes = tree->coord_indexes;
        pivot = indexes[lo];

        while (i < j) {
                while (i < j && D(tree, indexes[j], r) >= D(tree, pivot, r)) j--;
                /* Loop invariant: nums[j] > pivot or i == j */
                indexes[i] = indexes[j];
                while (i < j && D(tree, indexes[i], r) <= D(tree, pivot, r)) i++;
                /* Loop invariant: nums[i] < pivot or i == j */
                indexes[j] = indexes[i];
        }
        /* Loop invariant: i == j */
        indexes[i] = pivot;

        quicksort(tree, lo, i - 1, r);
        quicksort(tree, i + 1, hi, r);
}

static struct kdnode *kdnode_alloc(double *coord, long index, int r)
{
        struct kdnode *node = malloc(sizeof(*node));
        if (node != NULL) {
                memset(node, 0, sizeof(*node));
                node->coord = coord;
                node->coord_index = index;
                node->r = r;
        }
        return node;
}

static void kdnode_free(struct kdnode *node)
{
        free(node);
}

static int coord_cmp(double *c1, double *c2, int dim)
{
        int i;
        double ret;
        for (i = 0; i < dim; i++) {
                ret = *c1++ - *c2++;
                if (fabs(ret) >= DBL_EPSILON) {
                        return ret > 0 ? 1 : -1;
                }
        }

        if (fabs(ret) < DBL_EPSILON) {
                return 0;
        } else {
                return ret > 0 ? 1 : -1;
        }
}

static void knn_list_add(struct kdtree *tree, struct kdnode *node, double distance)
{
        if (node == NULL) return;

        struct knn_list *head = &tree->knn_list_head;
        struct knn_list *p = head->prev;
        if (tree->knn_num == 1) {
                if (p->distance > distance) {
                        p = p->prev;
                }
        } else {
                while (p != head && p->distance > distance) {
                        p = p->prev;
                }
        }

        if (p == head || coord_cmp(p->node->coord, node->coord, tree->dim)) {
                struct knn_list *log = malloc(sizeof(*log));
                if (log != NULL) {
                        log->node = node;
                        log->distance = distance;
                        log->prev = p;
                        log->next = p->next;
                        p->next->prev = log;
                        p->next = log;
                        tree->knn_num++;
                }
        }
}

static void knn_list_adjust(struct kdtree *tree, struct kdnode *node, double distance)
{
        if (node == NULL) return;

        struct knn_list *head = &tree->knn_list_head;
        struct knn_list *p = head->prev;
        if (tree->knn_num == 1) {
                if (p->distance > distance) {
                        p = p->prev;
                }
        } else {
                while (p != head && p->distance > distance) {
                        p = p->prev;
                }
        }

        if (p == head || coord_cmp(p->node->coord, node->coord, tree->dim)) {
                struct knn_list *log = head->prev;
                /* Replace the original max one */
                log->node = node;
                log->distance = distance;
                /* Remove from the max position */
                head->prev = log->prev;
                log->prev->next = head;
                /* insert as a new one */
                log->prev = p;
                log->next = p->next;
                p->next->prev = log;
                p->next = log;
        }
}

static void knn_list_clear(struct kdtree *tree)
{
        if (tree->knn_num > 0) {
                struct knn_list *head = &tree->knn_list_head;
                struct knn_list *p = head->next;
                while (p != head) {
                        struct knn_list *prev = p;
                        p = p->next;
                        free(prev);
                }
                tree->knn_num = 0;
        }

        tree->knn_list_head.next = &tree->knn_list_head;
        tree->knn_list_head.prev = &tree->knn_list_head;
        tree->knn_list_head.node = NULL;
        tree->knn_list_head.distance = 0;
}

static void resize(struct kdtree *tree)
{
        tree->capacity *= 2;
        tree->coords = realloc(tree->coords, tree->dim * sizeof(double) * tree->capacity);
        tree->coord_table = realloc(tree->coord_table, sizeof(double *) * tree->capacity);
        tree->coord_indexes = realloc(tree->coord_indexes, sizeof(long) * tree->capacity);
        tree->coord_deleted = realloc(tree->coord_deleted, sizeof(char) * tree->capacity);
        tree->coord_passed = realloc(tree->coord_passed, sizeof(char) * tree->capacity);
        coord_table_reset(tree);
        coord_index_reset(tree);
        coord_deleted_reset(tree);
        coord_passed_reset(tree);
}

static void kdnode_dump(struct kdnode *node, int dim)
{
        int i;
        if (node->coord != NULL) {
                printf("(");
                for (i = 0; i < dim; i++) {
                        if (i != dim - 1) {
                                printf("%.2f,", node->coord[i]);
                        } else {
                                printf("%.2f)\n", node->coord[i]);
                        }
                }
        } else {
                printf("(none)\n");
        }
}

void kdtree_insert(struct kdtree *tree, double *coord)
{
        if (tree->count + 1 > tree->capacity) {
                resize(tree);
        }
        memcpy(tree->coord_table[tree->count++], coord, tree->dim * sizeof(double));
}

static void knn_pickup(struct kdtree *tree, struct kdnode *node, double *target, int k)
{
        double dist = distance(node->coord, target, tree->dim);
        if (tree->knn_num < k) {
                knn_list_add(tree, node, dist);
        } else {
                if (dist < knn_max(tree)) {
                        knn_list_adjust(tree, node, dist);
                } else if (fabs(dist - knn_max(tree)) < DBL_EPSILON) {
                        knn_list_add(tree, node, dist);
                }
        }
}

static void kdtree_search_recursive(struct kdtree *tree, struct kdnode *node, double *target, int k, int *pickup)
{
        if (node == NULL) {
                return;
        }

        int r = node->r;

        if (is_leaf(node)) {
                *pickup = 1;
        } else {
                if (target[r] <= node->coord[r]) {
                        kdtree_search_recursive(tree, node->left, target, k, pickup);
                        if ((*pickup && knn_search_on(tree, k, node->coord[r], target[r])) || node->left == NULL) {
                                kdtree_search_recursive(tree, node->right, target, k, pickup);
                        }
                } else {
                        kdtree_search_recursive(tree, node->right, target, k, pickup);
                        if ((*pickup && knn_search_on(tree, k, node->coord[r], target[r])) || node->right == NULL) {
                                kdtree_search_recursive(tree, node->left, target, k, pickup);
                        }
                }
        }

        /* back track and pick up  */
        if (*pickup) {
                knn_pickup(tree, node, target, k);
        }
}

void kdtree_knn_search(struct kdtree *tree, double *target, int k)
{
        if (k > 0) {
                int pickup = 0;
                knn_list_clear(tree);
                kdtree_search_recursive(tree, tree->root, target, k, &pickup);
        }
}

void kdtree_delete(struct kdtree *tree, double *coord)
{
        int r = 0;
        struct kdnode *node = tree->root;
        struct kdnode *parent = node;

        while (node != NULL) {
                if (node->coord == NULL) {
                        if (parent->right->coord == NULL) {
                                break;
                        } else {
                                node = parent->right;
                                continue;
                        }
                }

                if (coord[r] < node->coord[r]) {
                        parent = node;
                        node = node->left;
                } else if (coord[r] > node->coord[r]) {
                        parent = node;
                        node = node->right;
                } else {
                        int ret = coord_cmp(coord, node->coord, tree->dim);
                        if (ret < 0) {
                                parent = node;
                                node = node->left;
                        } else if (ret > 0) {
                                parent = node;
                                node = node->right;
                        } else {
                                node->coord = NULL;
                                break;
                        }
                }
                r = (r + 1) % tree->dim;
        }
}

static void kdnode_build(struct kdtree *tree, struct kdnode **nptr, int r, long low, long high)
{
        /* BST preorder constructure */
        if (low == high) {
                long index = tree->coord_indexes[low];
                *nptr = kdnode_alloc(tree->coord_table[index], index, r);
        } else if (low < high) {
                /* Sort and fetch the median to build a balanced BST */
                quicksort(tree, low, high, r);
                long median = low + (high - low) / 2;
                long median_index = tree->coord_indexes[median];
                struct kdnode *node = *nptr = kdnode_alloc(tree->coord_table[median_index], median_index, r);
                r = (r + 1) % tree->dim;
                kdnode_build(tree, &node->left, r, low, median - 1);
                kdnode_build(tree, &node->right, r, median + 1, high);
        }
}

static void kdtree_build(struct kdtree *tree)
{
        kdnode_build(tree, &tree->root, 0, 0, tree->count - 1);
}

void kdtree_rebuild(struct kdtree *tree)
{
        long i, j;
        size_t size_of_coord = tree->dim * sizeof(double);
        for (i = 0, j = 0; j < tree->count; i++, j++) {
                while (j < tree->count && tree->coord_deleted[j]) {
                        j++;
                }
                if (i != j && j < tree->count) {
                        memcpy(tree->coord_table[i], tree->coord_table[j], size_of_coord);
                        tree->coord_deleted[i] = 0;
                }
        }
        tree->count = i;
        coord_index_reset(tree);
        kdtree_build(tree);
}

struct kdtree *kdtree_init(int dim)
{
        struct kdtree *tree = malloc(sizeof(*tree));
        if (tree != NULL) {
                tree->root = NULL;
                tree->dim = dim;
                tree->count = 0;
                tree->capacity = 65536;
                tree->knn_num = 0;
                tree->coords = malloc(dim * sizeof(double) * tree->capacity);
                tree->coord_table = malloc(sizeof(double *) * tree->capacity);
                tree->coord_indexes = malloc(sizeof(long) * tree->capacity);
                tree->coord_deleted = malloc(sizeof(char) * tree->capacity);
                tree->coord_passed = malloc(sizeof(char) * tree->capacity);
                coord_index_reset(tree);
                coord_table_reset(tree);
                coord_deleted_reset(tree);
                coord_passed_reset(tree);
        }
        return tree;
}

static void kdnode_destroy(struct kdnode *node)
{
        if (node == NULL) return;
        kdnode_destroy(node->left);
        kdnode_destroy(node->right);
        kdnode_free(node);
}

void kdtree_destroy(struct kdtree *tree)
{
        kdnode_destroy(tree->root);
        knn_list_clear(tree);
        free(tree->coords);
        free(tree->coord_table);
        free(tree->coord_indexes);
        free(tree->coord_deleted);
        free(tree->coord_passed);
        free(tree);
}

#define _KDTREE_DEBUG

#ifdef _KDTREE_DEBUG
struct kdnode_backlog {
        struct kdnode *node;
        int next_sub_idx;
};

void kdtree_dump(struct kdtree *tree)
{
        int level = 0;
        struct kdnode *node = tree->root;
        struct kdnode_backlog nbl, *p_nbl = NULL;
        struct kdnode_backlog nbl_stack[KDTREE_MAX_LEVEL];
        struct kdnode_backlog *top = nbl_stack;

        for (; ;) {
                if (node != NULL) {
                        /* Fetch the pop-up backlogged node's sub-id.
                         * If not backlogged, fetch the first sub-id. */
                        int sub_idx = p_nbl != NULL ? p_nbl->next_sub_idx : KDTREE_RIGHT_INDEX;

                        /* Backlog should be left in next loop */
                        p_nbl = NULL;

                        /* Backlog the node */
                        if (is_leaf(node) || sub_idx == KDTREE_LEFT_INDEX) {
                                top->node = NULL;
                                top->next_sub_idx = KDTREE_RIGHT_INDEX;
                        } else {
                                top->node = node;
                                top->next_sub_idx = KDTREE_LEFT_INDEX;
                        }
                        top++;
                        level++;

                        /* Draw lines as long as sub_idx is the first one */
                        if (sub_idx == KDTREE_RIGHT_INDEX) {
                                int i;
                                for (i = 1; i < level; i++) {
                                        if (i == level - 1) {
                                                printf("%-8s", "+-------");
                                        } else {
                                                if (nbl_stack[i - 1].node != NULL) {
                                                        printf("%-8s", "|");
                                                } else {
                                                        printf("%-8s", " ");
                                                }
                                        }
                                }
                                kdnode_dump(node, tree->dim);
                        }

                        /* Move down according to sub_idx */
                        node = sub_idx == KDTREE_LEFT_INDEX ? node->left : node->right;
                } else {
                        p_nbl = top == nbl_stack ? NULL : --top;
                        if (p_nbl == NULL) {
                                /* End of traversal */
                                break;
                        }
                        node = p_nbl->node;
                        level--;
                }
        }
}
#endif


// (Includes and struct definitions from kdtree.h)
// (kdnode_dump helper function from original kdtree.c)

/* * Helper struct for our new Root-Left-Right stack.
 * We need to know the node and its level.
 */
struct kdnode_dump_item {
        struct kdnode *node;
        int level;
};

/*
 * This is the modified kdtree_dump function.
 * It uses a standard iterative Pre-order (Root-Left-Right) traversal.
 *
 * It manages the line-art state explicitly using a 
 * 'level_states' array.
 */
void kdtree_dump_simple(struct kdtree *tree)
{
        if (tree->root == NULL) {
                printf("Tree is empty.\n");
                return;
        }

        /* * 1. Create our stack
         */
        struct kdnode_dump_item stack[KDTREE_MAX_LEVEL];
        int top = -1;

        /*
         * 2. Create state for line-drawing
         * This array tracks whether to draw a '|' at a given level.
         * 1 = draw '|', 0 = draw ' '
         */
        int level_states[KDTREE_MAX_LEVEL];
        memset(level_states, 0, sizeof(level_states));
        
        /*
         * 3. Push the root node to start
         */
        top++;
        stack[top].node = tree->root;
        stack[top].level = 0;

        while (top != -1) {
                /*
                 * Pop a node from the stack
                 */
                struct kdnode_dump_item current_item = stack[top--];
                struct kdnode *node = current_item.node;
                int level = current_item.level;

                /* --- This is the "Visit" step --- */
                /* Print the prefix lines ('|' or ' ') */
                int i;
                for (i = 0; i < level; i++) {
                        if (level_states[i]  == 2) {
                                printf("%-8s", "|");
                        } else {
                                printf("%-8s", " ");
                        }
                }
                
                /* Print the node itself */
                printf("%-8s", "+-------");
                kdnode_dump(node, tree->dim);
                /* --- End Visit --- */
                level_states[level]++;

                /*
                 * 4. Update line-drawing state for the *next* level
                 * If we have a left child, the right child (if it exists)
                 * will need a '|' at this level.
                 */
                if (node->left != NULL && node->right != NULL) {
                        level_states[level+1] = 1;
                } else {
                        level_states[level+1] = 0;
                }

                /*
                 * 5. Push children onto the stack (Root-Left-Right)
                 * We push RIGHT first, then LEFT.
                 */
                if (node->left != NULL) {
                        top++;
                        stack[top].node = node->left;
                        stack[top].level = level + 1;
                }

                if (node->right != NULL) {
                        top++;
                        stack[top].node = node->right;
                        stack[top].level = level + 1;
                }
                
                
        }
}
