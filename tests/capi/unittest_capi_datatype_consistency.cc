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
 * @brief Main gtest
 */
int
main (int argc, char **argv)
{
  int result = -1;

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
