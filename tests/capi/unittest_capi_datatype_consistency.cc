/* SPDX-License-Identifier: Apache-2.0 */
/**
 * @file        unittest_capi_datatype_consistency.cc
 * @date        06 Aug 2021
 * @brief       Unit test for data type consistency with frameworks and for
 *              common ML API utilities
 * @see         https://github.com/nnstreamer/api
 * @author      MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug         No known bugs
 */

/* NNStreamer Side */
#include <tensor_typedef.h>

/* ML API Side */
#include <ml-api-internal.h>
#include <nnstreamer.h>

/* GStreamer Side */
#include <gst/gst.h>

#include <gtest/gtest.h>

#include <climits>
#include <cstring>
#include <dlfcn.h>

#if defined(__TIZEN__) && defined(__FEATURE_CHECK_SUPPORT__)
#include <sys/wait.h>
#include <system_info.h>

static void feature_race_note_init (void);
#endif

/**
 * @brief Mutexes initialized and cleared by the thread that tracks them.
 * @details Every tensors-info handle initializes its own mutex when it is created and clears it when it is destroyed, so this tells which handles are left.
 */
typedef struct {
  guint num_init; /**< The number of g_mutex_init () calls */
  GHashTable *live; /**< Mutexes initialized and not cleared yet */
} mutex_track_s;

/** @brief The tracking of the current thread, NULL if it is off. */
static thread_local mutex_track_s *mutex_track = NULL;

/**
 * @brief Get the next definition of a symbol that this test overrides.
 */
static gpointer
get_next_symbol (const char *name)
{
  gpointer sym = dlsym (RTLD_NEXT, name);

  if (!sym)
    g_error ("Cannot find the symbol %s.", name);

  return sym;
}

/**
 * @brief Override of g_mutex_init () that records the mutex while the tracking is on.
 */
extern "C" void
g_mutex_init (GMutex *mutex)
{
  static auto next_fn = (void (*) (GMutex *)) get_next_symbol ("g_mutex_init");
  mutex_track_s *track = mutex_track;

#if defined(__TIZEN__) && defined(__FEATURE_CHECK_SUPPORT__)
  feature_race_note_init ();
#endif
  next_fn (mutex);

  if (track) {
    mutex_track = NULL;
    track->num_init++;
    g_hash_table_add (track->live, mutex);
    mutex_track = track;
  }
}

/**
 * @brief Override of g_mutex_clear () that marks a recorded mutex as cleared.
 */
extern "C" void
g_mutex_clear (GMutex *mutex)
{
  static auto next_fn = (void (*) (GMutex *)) get_next_symbol ("g_mutex_clear");
  mutex_track_s *track = mutex_track;

  if (track) {
    mutex_track = NULL;
    g_hash_table_remove (track->live, mutex);
    mutex_track = track;
  }

  next_fn (mutex);
}

/**
 * @brief Start tracking the mutexes of the current thread.
 */
static void
mutex_track_start (mutex_track_s *track)
{
  track->num_init = 0U;
  track->live = g_hash_table_new (g_direct_hash, g_direct_equal);
  mutex_track = track;
}

/**
 * @brief Stop tracking, and get the number of mutexes left initialized.
 */
static guint
mutex_track_stop (mutex_track_s *track)
{
  guint left;

  mutex_track = NULL;
  left = g_hash_table_size (track->live);
  g_hash_table_destroy (track->live);
  track->live = NULL;

  return left;
}

/**
 * @brief Check the consistency of nnstreamer data types.
 */
TEST (nnstreamer_datatypes, test_all_1)
{
  EXPECT_EQ ((int) NNS_TENSOR_RANK_LIMIT, (int) ML_TENSOR_RANK_LIMIT);
  EXPECT_EQ ((int) NNS_TENSOR_SIZE_LIMIT, (int) ML_TENSOR_SIZE_LIMIT);
  EXPECT_EQ (sizeof (tensor_dim), sizeof (ml_tensor_dimension));
  EXPECT_EQ (sizeof (tensor_dim[0]), sizeof (ml_tensor_dimension[0]));
  EXPECT_EQ ((int) _NNS_INT32, (int) ML_TENSOR_TYPE_INT32);
  EXPECT_EQ ((int) _NNS_UINT32, (int) ML_TENSOR_TYPE_UINT32);
  EXPECT_EQ ((int) _NNS_INT16, (int) ML_TENSOR_TYPE_INT16);
  EXPECT_EQ ((int) _NNS_UINT16, (int) ML_TENSOR_TYPE_UINT16);
  EXPECT_EQ ((int) _NNS_INT8, (int) ML_TENSOR_TYPE_INT8);
  EXPECT_EQ ((int) _NNS_UINT8, (int) ML_TENSOR_TYPE_UINT8);
  EXPECT_EQ ((int) _NNS_INT64, (int) ML_TENSOR_TYPE_INT64);
  EXPECT_EQ ((int) _NNS_UINT64, (int) ML_TENSOR_TYPE_UINT64);
  EXPECT_EQ ((int) _NNS_FLOAT64, (int) ML_TENSOR_TYPE_FLOAT64);
  EXPECT_EQ ((int) _NNS_FLOAT32, (int) ML_TENSOR_TYPE_FLOAT32);
  EXPECT_EQ ((int) _NNS_END, (int) ML_TENSOR_TYPE_UNKNOWN);
}

/**
 * @brief Check the consistency of nnstreamer data types. (negative cases)
 */
TEST (nnstreamer_datatypes, test_all_2_n)
{
  ml_tensors_info_h info;
  int ret;

  ret = ml_tensors_info_create (&info);
  EXPECT_EQ (ret, ML_ERROR_NONE);

  ret = ml_tensors_info_set_count (info, NNS_TENSOR_SIZE_LIMIT + 1);
  EXPECT_EQ (ret, ML_ERROR_INVALID_PARAMETER);

  ret = ml_tensors_info_destroy (info);
  EXPECT_EQ (ret, ML_ERROR_NONE);
}

/**
 * @brief Check the consistency of nnstreamer data types. (negative cases)
 */
TEST (nnstreamer_datatypes, test_all_3_n)
{
  ml_tensors_info_h info;
  int ret;

  ret = ml_tensors_info_create (&info);
  EXPECT_EQ (ret, ML_ERROR_NONE);

  ret = ml_tensors_info_set_count (info, 1);
  EXPECT_EQ (ret, ML_ERROR_NONE);

  ret = ml_tensors_info_set_tensor_type (info, 0, ML_TENSOR_TYPE_UNKNOWN);
  EXPECT_EQ (ret, ML_ERROR_INVALID_PARAMETER);
#ifndef FLOAT16_SUPPORT
  ret = ml_tensors_info_set_tensor_type (info, 0, ML_TENSOR_TYPE_FLOAT16);
  EXPECT_EQ (ret, ML_ERROR_NOT_SUPPORTED);
#endif

  ret = ml_tensors_info_destroy (info);
  EXPECT_EQ (ret, ML_ERROR_NONE);
}

/**
 * @brief Check the consistency of gstreamer data types.
 */
TEST (gstreamer_datatypes, test_all_1)
{
  EXPECT_EQ ((int) GST_STATE_VOID_PENDING, (int) ML_PIPELINE_STATE_UNKNOWN);
  EXPECT_EQ ((int) GST_STATE_NULL, (int) ML_PIPELINE_STATE_NULL);
  EXPECT_EQ ((int) GST_STATE_READY, (int) ML_PIPELINE_STATE_READY);
  EXPECT_EQ ((int) GST_STATE_PAUSED, (int) ML_PIPELINE_STATE_PAUSED);
  EXPECT_EQ ((int) GST_STATE_PLAYING, (int) ML_PIPELINE_STATE_PLAYING);
}

/**
 * @brief Test ml_strerror with valid and out-of-range error codes.
 */
TEST (nnstreamer_capi_common, strerror)
{
  const char *msg;

  msg = ml_strerror (ML_ERROR_INVALID_PARAMETER);
  ASSERT_NE (msg, nullptr);
  EXPECT_NE (strstr (msg, "(EINVAL)"), nullptr);
  EXPECT_EQ (ml_strerror (EINVAL), msg);

  EXPECT_EQ (ml_strerror (ML_ERROR_NONE), nullptr);
  EXPECT_EQ (ml_strerror (100000), nullptr);
  EXPECT_EQ (ml_strerror (-100000), nullptr);
}

/**
 * @brief Test ml_strerror with the extreme integer values.
 */
TEST (nnstreamer_capi_common, strerrorIntLimits_n)
{
  EXPECT_EQ (ml_strerror (INT_MIN), nullptr);
  EXPECT_EQ (ml_strerror (INT_MIN + 1), nullptr);
  EXPECT_EQ (ml_strerror (INT_MAX), nullptr);
}

/**
 * @brief Creates a tensors-info handle with one uint8 tensor of 4 bytes.
 */
static ml_tensors_info_h
create_test_info (bool flexible)
{
  ml_tensors_info_h info = NULL;
  ml_tensor_dimension dim = { 4, 1, 1, 1 };

  EXPECT_EQ (ml_tensors_info_create (&info), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_info_set_count (info, 1), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_info_set_tensor_type (info, 0, ML_TENSOR_TYPE_UINT8), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_info_set_tensor_dimension (info, 0, dim), ML_ERROR_NONE);

  if (flexible)
    ((ml_tensors_info_s *) info)->info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  return info;
}

/**
 * @brief Test _ml_tensors_info_create_from with valid tensors-info handles.
 */
TEST (nnstreamer_capi_common, infoCreateFrom)
{
  ml_tensors_info_h in, out = NULL;
  ml_tensors_info_s *_out;

  in = create_test_info (false);
  ASSERT_NE (in, nullptr);

  EXPECT_EQ (_ml_tensors_info_create_from (in, &out), ML_ERROR_NONE);
  ASSERT_NE (out, nullptr);
  EXPECT_NE (out, in);
  EXPECT_TRUE (ml_tensors_info_is_equal (in, out));
  _out = (ml_tensors_info_s *) out;
  EXPECT_FALSE (_out->is_extended);
  ml_tensors_info_destroy (out);
  ml_tensors_info_destroy (in);

  ASSERT_EQ (ml_tensors_info_create_extended (&in), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_info_set_count (in, 1), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_info_set_tensor_type (in, 0, ML_TENSOR_TYPE_UINT8), ML_ERROR_NONE);
  ml_tensor_dimension dim = { 4, 1, 1, 1, 1, 1, 2 };
  EXPECT_EQ (ml_tensors_info_set_tensor_dimension (in, 0, dim), ML_ERROR_NONE);

  out = NULL;
  EXPECT_EQ (_ml_tensors_info_create_from (in, &out), ML_ERROR_NONE);
  ASSERT_NE (out, nullptr);
  EXPECT_TRUE (ml_tensors_info_is_equal (in, out));
  _out = (ml_tensors_info_s *) out;
  EXPECT_TRUE (_out->is_extended);
  ml_tensors_info_destroy (out);
  ml_tensors_info_destroy (in);
}

/**
 * @brief Test _ml_tensors_info_create_from with an invalid source.
 * @details The output handle must not be returned (and leaked) when copying fails.
 */
TEST (nnstreamer_capi_common, infoCreateFromInvalid_n)
{
  ml_tensors_info_h in, out;
  mutex_track_s track;

  /* The handle created for out (one g_mutex_init ()) must be destroyed again. */
  ASSERT_EQ (ml_tensors_info_create (&in), ML_ERROR_NONE);
  out = NULL;
  mutex_track_start (&track);
  EXPECT_EQ (_ml_tensors_info_create_from (in, &out), ML_ERROR_INVALID_PARAMETER);
  EXPECT_EQ (mutex_track_stop (&track), 0U);
  EXPECT_EQ (track.num_init, 1U);
  EXPECT_EQ (out, nullptr);
  if (out)
    ml_tensors_info_destroy (out);
  ml_tensors_info_destroy (in);

  ASSERT_EQ (ml_tensors_info_create_extended (&in), ML_ERROR_NONE);
  out = NULL;
  mutex_track_start (&track);
  EXPECT_EQ (_ml_tensors_info_create_from (in, &out), ML_ERROR_INVALID_PARAMETER);
  EXPECT_EQ (mutex_track_stop (&track), 0U);
  EXPECT_EQ (track.num_init, 1U);
  EXPECT_EQ (out, nullptr);
  if (out)
    ml_tensors_info_destroy (out);
  ml_tensors_info_destroy (in);

  EXPECT_EQ (_ml_tensors_info_create_from (NULL, &out), ML_ERROR_INVALID_PARAMETER);
}

/**
 * @brief Test ml_tensors_data_set_tensor_data reallocates the buffer of a flexible tensor it owns.
 */
TEST (nnstreamer_capi_common, setTensorDataFlexible)
{
  ml_tensors_info_h info;
  ml_tensors_data_h data = NULL;
  const guint8 src[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
  void *raw = NULL;
  size_t raw_size = 0;

  info = create_test_info (true);
  ASSERT_EQ (ml_tensors_data_create (info, &data), ML_ERROR_NONE);

  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 4U), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 8U), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_data_get_tensor_data (data, 0, &raw, &raw_size), ML_ERROR_NONE);
  EXPECT_EQ (raw_size, 8U);
  EXPECT_TRUE (raw != NULL && memcmp (raw, src, 8U) == 0);

  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src + 6, 2U), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_data_get_tensor_data (data, 0, &raw, &raw_size), ML_ERROR_NONE);
  EXPECT_EQ (raw_size, 2U);
  EXPECT_TRUE (raw != NULL && memcmp (raw, src + 6, 2U) == 0);

  EXPECT_EQ (ml_tensors_data_destroy (data), ML_ERROR_NONE);
  ml_tensors_info_destroy (info);
}

/**
 * @brief Test a handle cloned without buffers (as for the output of ml_single_invoke) owns the buffers set later.
 */
TEST (nnstreamer_capi_common, setTensorDataFlexibleCloneNoAlloc)
{
  ml_tensors_info_h info;
  ml_tensors_data_h tmpl = NULL, data = NULL;
  const guint8 src[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
  void *raw = NULL;
  size_t raw_size = 0;

  info = create_test_info (true);
  ASSERT_EQ (_ml_tensors_data_create_no_alloc (info, &tmpl), ML_ERROR_NONE);
  ASSERT_EQ (_ml_tensors_data_clone_no_alloc ((ml_tensors_data_s *) tmpl, &data), ML_ERROR_NONE);

  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 8U), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 4U), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_data_get_tensor_data (data, 0, &raw, &raw_size), ML_ERROR_NONE);
  EXPECT_EQ (raw_size, 4U);
  EXPECT_TRUE (raw != NULL && memcmp (raw, src, 4U) == 0);

  EXPECT_EQ (ml_tensors_data_destroy (data), ML_ERROR_NONE);
  EXPECT_EQ (_ml_tensors_data_destroy_internal (tmpl, FALSE), ML_ERROR_NONE);
  ml_tensors_info_destroy (info);
}

/**
 * @brief Test a handle cloned from one with buffers does not own the shared buffers.
 */
TEST (nnstreamer_capi_common, setTensorDataCloneNoAllocShared_n)
{
  ml_tensors_info_h info;
  ml_tensors_data_h src_data = NULL, data = NULL;
  ml_tensors_data_s *_data;
  const guint8 src[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
  void *shared;

  info = create_test_info (true);
  ASSERT_EQ (ml_tensors_data_create (info, &src_data), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_data_set_tensor_data (src_data, 0, src, 4U), ML_ERROR_NONE);
  shared = ((ml_tensors_data_s *) src_data)->tensors[0].data;

  ASSERT_EQ (_ml_tensors_data_clone_no_alloc ((ml_tensors_data_s *) src_data, &data),
      ML_ERROR_NONE);
  _data = (ml_tensors_data_s *) data;
  EXPECT_EQ (_data->tensors[0].data, shared);

  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 8U), ML_ERROR_INVALID_PARAMETER);
  EXPECT_EQ (_data->tensors[0].data, shared);
  EXPECT_EQ (_data->tensors[0].size, 4U);

  EXPECT_EQ (_ml_tensors_data_destroy_internal (data, FALSE), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_data_destroy (src_data), ML_ERROR_NONE);
  ml_tensors_info_destroy (info);
}

/**
 * @brief Test ml_tensors_data_set_tensor_data does not reallocate a borrowed buffer.
 * @details The tensor points into memory the handle does not own (as in a sink or custom-filter callback), so it must not be freed.
 */
TEST (nnstreamer_capi_common, setTensorDataBorrowed_n)
{
  ml_tensors_info_h info;
  ml_tensors_data_h data = NULL;
  ml_tensors_data_s *_data;
  guint8 borrowed[4] = { 0 };
  const guint8 src[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };

  info = create_test_info (true);
  ASSERT_EQ (_ml_tensors_data_create_no_alloc (info, &data), ML_ERROR_NONE);
  _data = (ml_tensors_data_s *) data;

  /* No buffer yet: allocating one here would leak, the owner does not free it. */
  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 4U), ML_ERROR_INVALID_PARAMETER);
  EXPECT_EQ (_data->tensors[0].data, nullptr);

  _data->tensors[0].data = borrowed;
  _data->tensors[0].size = sizeof (borrowed);

  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 8U), ML_ERROR_INVALID_PARAMETER);
  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 2U), ML_ERROR_INVALID_PARAMETER);
  EXPECT_EQ (_data->tensors[0].data, (void *) borrowed);
  EXPECT_EQ (_data->tensors[0].size, sizeof (borrowed));

  /* The same size is copied into the borrowed buffer. */
  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 4U), ML_ERROR_NONE);
  EXPECT_EQ (_data->tensors[0].data, (void *) borrowed);
  EXPECT_EQ (memcmp (borrowed, src, 4U), 0);

  EXPECT_EQ (_ml_tensors_data_destroy_internal (data, FALSE), ML_ERROR_NONE);
  ml_tensors_info_destroy (info);
}

/** @brief The number of calls to test_data_destroy_cb (). */
static int destroy_cb_count = 0;

/**
 * @brief Destroy callback that releases the buffers of a tensors-data handle.
 */
static int
test_data_destroy_cb (void *handle, void *user_data)
{
  ml_tensors_data_s *_data = (ml_tensors_data_s *) handle;
  guint i;

  (void) user_data;
  for (i = 0; i < _data->num_tensors; i++)
    g_clear_pointer (&_data->tensors[i].data, g_free);

  destroy_cb_count++;
  return ML_ERROR_NONE;
}

/**
 * @brief Test ml_tensors_data_set_tensor_data does not reallocate a buffer released by a destroy callback.
 */
TEST (nnstreamer_capi_common, setTensorDataDestroyCb_n)
{
  ml_tensors_info_h info;
  ml_tensors_data_h data = NULL;
  ml_tensors_data_s *_data;
  const guint8 src[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
  void *buffer;

  info = create_test_info (true);
  ASSERT_EQ (ml_tensors_data_create (info, &data), ML_ERROR_NONE);
  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 4U), ML_ERROR_NONE);

  _data = (ml_tensors_data_s *) data;
  buffer = _data->tensors[0].data;
  _data->destroy = test_data_destroy_cb;
  _data->user_data = NULL;

  EXPECT_EQ (ml_tensors_data_set_tensor_data (data, 0, src, 8U), ML_ERROR_INVALID_PARAMETER);
  EXPECT_EQ (_data->tensors[0].data, buffer);
  EXPECT_EQ (_data->tensors[0].size, 4U);

  destroy_cb_count = 0;
  EXPECT_EQ (ml_tensors_data_destroy (data), ML_ERROR_NONE);
  EXPECT_EQ (destroy_cb_count, 1);
  ml_tensors_info_destroy (info);
}

#if defined(__TIZEN__) && defined(__FEATURE_CHECK_SUPPORT__)
/** @brief The argument that runs this binary as the child process of featureInitConcurrentFirstCallers. */
#define FEATURE_RACE_ARG "--feature-init-race"

/** @brief The number of threads that call the feature check first, at the same time. */
#define FEATURE_RACE_THREADS (8)

/** @brief The path of this test binary, to run it again as the child process. */
static const char *test_program = NULL;

/**
 * @brief State shared by the threads that call the feature check first.
 */
typedef struct {
  gint ready; /**< The number of threads waiting for the start (atomic) */
  gint go; /**< Non-zero when the threads may start (atomic) */
  gint init_threads; /**< The number of threads that allocated memory or initialized a mutex in the feature check (atomic) */
  gint probe; /**< The number of allocations and mutex inits seen while probing the overrides (atomic) */
  gint system_info_calls; /**< The number of system_info_get_platform_bool () calls (atomic) */
} feature_race_s;

/** @brief The state of the race in the child process. */
static feature_race_s feature_race;

/** @brief True while the current thread is in the feature check of the race. */
static thread_local bool feature_race_in_call = false;

/** @brief True once the current thread is counted in feature_race.init_threads. */
static thread_local bool feature_race_counted = false;

/** @brief True while the current thread probes that the overrides see the calls of the library. */
static thread_local bool feature_race_probing = false;

/**
 * @brief Record that the current thread allocates memory or initializes a mutex.
 * @details In the race, the first such thread waits for a second one, so that every first caller reaches an initialization that is not serialized.
 */
static void
feature_race_note_init (void)
{
  gint64 end_time;

  if (feature_race_probing) {
    g_atomic_int_inc (&feature_race.probe);
    return;
  }

  if (!feature_race_in_call || feature_race_counted)
    return;

  feature_race_counted = true;
  if (g_atomic_int_add (&feature_race.init_threads, 1) == 0) {
    end_time = g_get_monotonic_time () + 2 * G_TIME_SPAN_SECOND;
    while (g_atomic_int_get (&feature_race.init_threads) < 2
           && g_get_monotonic_time () < end_time)
      g_usleep (1000);
  }
}

/**
 * @brief Override of g_malloc0 () that records the allocations of the race.
 */
extern "C" gpointer
g_malloc0 (gsize n_bytes)
{
  static auto next_fn = (gpointer (*) (gsize)) get_next_symbol ("g_malloc0");

  feature_race_note_init ();
  return next_fn (n_bytes);
}

/**
 * @brief Override of g_malloc0_n () that records the allocations of the race.
 */
extern "C" gpointer
g_malloc0_n (gsize n_blocks, gsize n_block_bytes)
{
  static auto next_fn = (gpointer (*) (gsize, gsize)) get_next_symbol ("g_malloc0_n");

  feature_race_note_init ();
  return next_fn (n_blocks, n_block_bytes);
}

/**
 * @brief Override of g_try_malloc0 () that records the allocations of the race.
 */
extern "C" gpointer
g_try_malloc0 (gsize n_bytes)
{
  static auto next_fn = (gpointer (*) (gsize)) get_next_symbol ("g_try_malloc0");

  feature_race_note_init ();
  return next_fn (n_bytes);
}

/**
 * @brief Override of g_try_malloc0_n () that records the allocations of the race.
 */
extern "C" gpointer
g_try_malloc0_n (gsize n_blocks, gsize n_block_bytes)
{
  static auto next_fn = (gpointer (*) (gsize, gsize)) get_next_symbol ("g_try_malloc0_n");

  feature_race_note_init ();
  return next_fn (n_blocks, n_block_bytes);
}

/**
 * @brief Stub of the Tizen system information that supports every feature.
 */
extern "C" int
system_info_get_platform_bool (const char *key, bool *value)
{
  (void) key;
  g_atomic_int_inc (&feature_race.system_info_calls);
  *value = true;
  return SYSTEM_INFO_ERROR_NONE;
}

/**
 * @brief Thread that calls the feature check for the first time in the process.
 */
static gpointer
feature_race_thread (gpointer data)
{
  gint64 end_time = g_get_monotonic_time () + 5 * G_TIME_SPAN_SECOND;
  int status;

  (void) data;
  g_atomic_int_inc (&feature_race.ready);
  while (!g_atomic_int_get (&feature_race.go) && g_get_monotonic_time () < end_time)
    g_thread_yield ();

  feature_race_in_call = true;
  status = _ml_tizen_get_feature_enabled (ML_FEATURE);
  feature_race_in_call = false;

  return GINT_TO_POINTER (status);
}

/**
 * @brief Run the feature check from several threads at once, before any feature state is set.
 * @return 0 if every thread succeeds and at most one of them initializes the feature state, 1 otherwise.
 */
static int
feature_race_run (void)
{
  GThread *threads[FEATURE_RACE_THREADS];
  ml_tensors_info_h info = NULL;
  gint64 end_time;
  int failed = 0;
  int i, status;

  for (i = 0; i < FEATURE_RACE_THREADS; i++)
    threads[i] = g_thread_new ("feature-race", feature_race_thread, NULL);

  end_time = g_get_monotonic_time () + 5 * G_TIME_SPAN_SECOND;
  while (g_atomic_int_get (&feature_race.ready) < FEATURE_RACE_THREADS
         && g_get_monotonic_time () < end_time)
    g_usleep (1000);
  g_atomic_int_set (&feature_race.go, 1);

  for (i = 0; i < FEATURE_RACE_THREADS; i++) {
    status = GPOINTER_TO_INT (g_thread_join (threads[i]));
    if (status != ML_ERROR_NONE) {
      g_printerr ("Thread %d: the feature check returned %d.\n", i, status);
      failed = 1;
    }
  }

  /* The library's own allocation and mutex init must reach the overrides, or the race proves nothing. */
  feature_race_probing = true;
  status = ml_tensors_info_create (&info);
  feature_race_probing = false;
  if (status == ML_ERROR_NONE)
    ml_tensors_info_destroy (info);

  if (g_atomic_int_get (&feature_race.ready) != FEATURE_RACE_THREADS
      || g_atomic_int_get (&feature_race.system_info_calls) < 1
      || g_atomic_int_get (&feature_race.probe) < 1 || status != ML_ERROR_NONE) {
    g_printerr ("The race was not set up.\n");
    failed = 1;
  }

  if (g_atomic_int_get (&feature_race.init_threads) > 1) {
    g_printerr ("%d first callers initialized the feature state.\n",
        g_atomic_int_get (&feature_race.init_threads));
    failed = 1;
  }

  g_print ("feature-init-race: ready=%d init_threads=%d system_info_calls=%d probe=%d failed=%d\n",
      g_atomic_int_get (&feature_race.ready), g_atomic_int_get (&feature_race.init_threads),
      g_atomic_int_get (&feature_race.system_info_calls),
      g_atomic_int_get (&feature_race.probe), failed);

  return failed;
}

/**
 * @brief Test that concurrent first callers of the feature check initialize its state once.
 * @details The state is set up before this case runs, so a new process of this binary runs the race.
 */
TEST (nnstreamer_capi_common, featureInitConcurrentFirstCallers)
{
  gchar *child_argv[] = { (gchar *) test_program, (gchar *) FEATURE_RACE_ARG, NULL };
  gchar *out = NULL, *err = NULL;
  GError *error = NULL;
  gint wait_status = -1;
  gboolean spawned;

  ASSERT_NE (test_program, nullptr);
  spawned = g_spawn_sync (NULL, child_argv, NULL, (GSpawnFlags) 0, NULL, NULL,
      &out, &err, &wait_status, &error);
  EXPECT_TRUE (spawned) << (error ? error->message : "");
  if (spawned) {
    EXPECT_TRUE (WIFEXITED (wait_status)) << out << err;
    EXPECT_EQ (WEXITSTATUS (wait_status), 0) << out << err;
    EXPECT_NE (strstr (out, "failed=0"), nullptr) << out << err;
  }

  g_clear_error (&error);
  g_free (out);
  g_free (err);
}
#endif /* __TIZEN__ && __FEATURE_CHECK_SUPPORT__ */

/**
 * @brief Main gtest
 */
int
main (int argc, char **argv)
{
  int result = -1;

#if defined(__TIZEN__) && defined(__FEATURE_CHECK_SUPPORT__)
  /* The child process runs the race before any feature state is set. */
  if (argc == 2 && g_str_equal (argv[1], FEATURE_RACE_ARG))
    return feature_race_run ();
  test_program = argv[0];
#endif

  try {
    testing::InitGoogleTest (&argc, argv);
  } catch (...) {
    g_warning ("catch 'testing::internal::<unnamed>::ClassUniqueToAlwaysTrue'");
  }

  /* ignore tizen feature status while running the testcases */
  set_feature_state (ML_FEATURE, SUPPORTED);

  try {
    result = RUN_ALL_TESTS ();
  } catch (...) {
    g_warning ("catch `testing::internal::GoogleTestFailureException`");
  }

  set_feature_state (ML_FEATURE, NOT_CHECKED_YET);

  return result;
}
