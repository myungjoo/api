/**
 * @file        unittest_capi_service_training_offloading.cc
 * @date        5 April 2024
 * @brief       Unit test for ML Service C-API training offloading service.
 * @see         https://github.com/nnstreamer/api
 * @author      Hyunil Park <hyunil46.park@samsung.com>
 * @bug         No known bugs
 */

#include <gtest/gtest.h>
#include <ml-api-inference-pipeline-internal.h>
#include <ml-api-internal.h>
#include <ml-api-service-private.h>
#include <ml-api-service.h>

#include "ml-api-service-offloading.h"
#include "ml-api-service-training-offloading.h"
#include "unittest_error_hook.hh"
#include "unittest_util.h"

/**
 * @brief Test base class for Database of ML Service API.
 */
class MLServiceTrainingOffloading : public ::testing::Test
{
  protected:
  static GTestDBus *dbus;

  /**
   * @brief Setup method for entire testsuite.
   */
  static void SetUpTestSuite ()
  {
    g_autofree gchar *services_dir
        = g_build_filename (EXEC_PREFIX, "ml-test", "services", NULL);

    dbus = g_test_dbus_new (G_TEST_DBUS_NONE);
    ASSERT_NE (nullptr, dbus);

    g_test_dbus_add_service_dir (dbus, services_dir);
    g_test_dbus_up (dbus);
  }

  /**
   * @brief Teardown method for entire testsuite.
   */
  static void TearDownTestSuite ()
  {
    g_test_dbus_down (dbus);
    g_object_unref (dbus);
  }
};

/**
 * @brief GTestDbus object to run ml-agent.
 */
GTestDBus *MLServiceTrainingOffloading::dbus = nullptr;

/**
 * @brief Callback function for reply test.
 */
static void
_receive_trained_model_cb (ml_service_event_e event, ml_information_h event_data, void *user_data)
{
  gboolean ret = FALSE;
  const gchar *root_path = g_getenv ("MLAPI_SOURCE_ROOT_PATH");
  g_autofree gchar *file_path
      = g_build_filename (root_path, "tests", "test_models", "models", NULL);
  ASSERT_TRUE (g_file_test (file_path, G_FILE_TEST_IS_DIR));
  g_autofree gchar *registered_trained_model_path = g_build_filename (root_path,
      "tests", "test_models", "models", "registered-trained-model.bin", NULL);

  /** @todo  case value '4' not in enumerated type 'ml_service_event_e', so it is necessary casting. */
  switch ((int) event) {
    case ML_SERVICE_EVENT_REPLY:
      {
        g_debug ("Get ML_SERVICE_EVENT_REPLY and received trained model");
        ret = g_file_test (registered_trained_model_path, G_FILE_TEST_EXISTS);
        EXPECT_EQ (TRUE, ret);
        break;
      }
    default:
      break;
  }
}

/**
 * @brief Callback function for sink node.
 */
static void
_sink_register_cb (ml_service_event_e event, ml_information_h event_data, void *user_data)
{
  ml_tensors_data_h data = NULL;
  double *output = NULL;
  size_t data_size = 0;
  int status;
  double result_data[4];
  char *output_node_name = NULL;

  switch (event) {
    case ML_SERVICE_EVENT_NEW_DATA:
      ASSERT_TRUE (event_data != NULL);

      status = ml_information_get (event_data, "name", (void **) &output_node_name);
      EXPECT_EQ (status, ML_ERROR_NONE);
      EXPECT_STREQ (output_node_name, "training_result");

      status = ml_information_get (event_data, "data", &data);
      EXPECT_EQ (status, ML_ERROR_NONE);

      status = ml_tensors_data_get_tensor_data (data, 0, (void **) &output, &data_size);
      EXPECT_EQ (status, ML_ERROR_NONE);
      break;
    default:
      break;
  }

  if (output) {
    for (int i = 0; i < 4; i++)
      result_data[i] = output[i];

    g_debug ("name:%s >> [training_loss: %f, training_accuracy: %f, validation_loss: %f, validation_accuracy: %f]",
        output_node_name, result_data[0], result_data[1], result_data[2],
        result_data[3]);
  }
}

/**
 * @brief Start thread (sender).
*/
static gpointer
sender_start_thread (gpointer data)
{
  ml_service_h sender_h = (ml_service_h) data;

  ml_service_start (sender_h);
  return NULL;
}

/**
 * @brief Start thread (receiver).
*/
static gpointer
receiver_start_thread (gpointer data)
{
  ml_service_h receiver_h = (ml_service_h) data;

  ml_service_start (receiver_h);
  return NULL;
}

/**
 * @brief full test for training offloading services.
 */
TEST_F (MLServiceTrainingOffloading, trainingOffloading_p)
{
  int status;
  ml_service_h receiver_h;
  ml_service_h sender_h;

  GThread *start_thread = NULL;
  GThread *receive_thread = NULL;
  const gchar *root_path = g_getenv ("MLAPI_SOURCE_ROOT_PATH");
  g_autofree gchar *file_path
      = g_build_filename (root_path, "tests", "test_models", "models", NULL);
  ASSERT_TRUE (g_file_test (file_path, G_FILE_TEST_IS_DIR));
  g_autofree gchar *trained_model_path = g_build_filename (
      root_path, "tests", "test_models", "models", "trained-model.bin", NULL);

  /* If you run the sender without running the receiver first, a connect error occurs in nns-edge. */
  guint avail_port = get_available_port ();
  g_autofree gchar *receiver_config
      = prepare_test_config ("training_offloading_receiver.conf", avail_port);
  g_autofree gchar *sender_config
      = prepare_test_config ("training_offloading_sender.conf", avail_port);

  status = ml_service_new (receiver_config, &receiver_h);
  ASSERT_EQ (status, ML_ERROR_NONE);

  status = ml_service_new (sender_config, &sender_h);
  ASSERT_EQ (status, ML_ERROR_NONE);

  /* A path to app rw path */
  status = ml_service_set_information (sender_h, "path", file_path);
  EXPECT_EQ (status, ML_ERROR_NONE);
  /* A path to app rw path */
  status = ml_service_set_information (receiver_h, "path", file_path);
  EXPECT_EQ (status, ML_ERROR_NONE);

  status = ml_service_set_event_cb (sender_h, _receive_trained_model_cb, NULL);
  EXPECT_EQ (status, ML_ERROR_NONE);

  status = ml_service_set_event_cb (receiver_h, _sink_register_cb, NULL);
  EXPECT_EQ (status, ML_ERROR_NONE);

  /**
   * Use thread, if the test app uses the same thread as the receiver and sender,
   * when the receiver does lock for wait required file, the sender will not work.
   */
  start_thread = g_thread_new (
      "sender_start_thread", (GThreadFunc) sender_start_thread, sender_h);
  receive_thread = g_thread_new (
      "receiver_start_thread", (GThreadFunc) receiver_start_thread, receiver_h);

  /**
   * The pipeline is designed to perform training and validation.
   * When nntrainer finishes training, the model is created.
   * Therefore, validation time is given for TC.
   */
  int loop = 120;
  while (loop--) {
    if (g_file_test (trained_model_path, G_FILE_TEST_EXISTS)) {
      g_usleep (1000000);
      break;
    }
    g_usleep (100000);
  }

  ml_service_stop (sender_h);
  ml_service_stop (receiver_h);

  if (start_thread) {
    g_thread_join (start_thread);
    start_thread = NULL;
  }
  if (receive_thread) {
    g_thread_join (receive_thread);
    receive_thread = NULL;
  }

  status = ml_service_destroy (receiver_h);
  EXPECT_EQ (ML_ERROR_NONE, status);

  status = ml_service_destroy (sender_h);
  EXPECT_EQ (ML_ERROR_NONE, status);

  EXPECT_EQ (g_remove (receiver_config), 0);
  EXPECT_EQ (g_remove (sender_config), 0);
}

/**
 * @brief Test _ml_service_training_offloading_create with invalid param.
 */
TEST_F (MLServiceTrainingOffloading, createInvalidParam1_n)
{
  int status;
  ml_service_s *mls;

  mls = _ml_service_create_internal (ML_SERVICE_TYPE_OFFLOADING);
  ASSERT_NE (nullptr, mls);

  status = _ml_service_training_offloading_create (mls, NULL);
  EXPECT_EQ (ML_ERROR_INVALID_PARAMETER, status);

  status = _ml_service_offloading_release_internal (mls);
  EXPECT_EQ (ML_ERROR_NONE, status);
}

/**
 * @brief Test _ml_service_training_offloading_create with invalid param.
 */
TEST_F (MLServiceTrainingOffloading, createInvalidParam2_n)
{
  int status;

  g_autoptr (JsonParser) parser = NULL;
  g_autofree gchar *json_string = NULL;
  JsonNode *root;
  JsonObject *object;

  guint avail_port = get_available_port ();
  g_autofree gchar *receiver_config
      = prepare_test_config ("training_offloading_receiver.conf", avail_port);

  ASSERT_TRUE (g_file_get_contents (receiver_config, &json_string, NULL, NULL));
  parser = json_parser_new ();
  ASSERT_TRUE (json_parser_load_from_data (parser, json_string, -1, NULL));
  root = json_parser_get_root (parser);
  ASSERT_NE (nullptr, root);
  object = json_node_get_object (root);
  ASSERT_NE (nullptr, object);

  JsonObject *offloading = json_object_get_object_member (object, "offloading");
  status = _ml_service_training_offloading_create (NULL, offloading);
  EXPECT_EQ (ML_ERROR_INVALID_PARAMETER, status);

  EXPECT_EQ (g_remove (receiver_config), 0);
}

/**
 * @brief Test _ml_service_training_offloading_create.
 */
TEST_F (MLServiceTrainingOffloading, create_p)
{
  int status;
  ml_service_s *mls;

  g_autoptr (JsonParser) parser = NULL;
  g_autofree gchar *json_string = NULL;
  JsonNode *root;
  JsonObject *object;

  guint avail_port = get_available_port ();
  g_autofree gchar *receiver_config
      = prepare_test_config ("training_offloading_receiver.conf", avail_port);

  ASSERT_TRUE (g_file_get_contents (receiver_config, &json_string, NULL, NULL));
  parser = json_parser_new ();
  ASSERT_TRUE (json_parser_load_from_data (parser, json_string, -1, NULL));
  root = json_parser_get_root (parser);
  ASSERT_NE (nullptr, root);
  object = json_node_get_object (root);
  ASSERT_NE (nullptr, object);

  mls = _ml_service_create_internal (ML_SERVICE_TYPE_OFFLOADING);
  ASSERT_NE (nullptr, mls);

  status = _ml_service_offloading_create (mls, object);
  /* nns-edge error occurs because there is no remote to connect to. */
  EXPECT_EQ (ML_ERROR_NONE, status);

  /* An offloading instance must be created first. */
  JsonObject *offloading = json_object_get_object_member (object, "offloading");
  status = _ml_service_training_offloading_create (mls, offloading);
  EXPECT_EQ (ML_ERROR_NONE, status);

  status = _ml_service_training_offloading_destroy (mls);
  EXPECT_EQ (ML_ERROR_NONE, status);

  status = _ml_service_offloading_release_internal (mls);
  EXPECT_EQ (ML_ERROR_NONE, status);

  EXPECT_EQ (g_remove (receiver_config), 0);
}

/**
 * @brief Test _ml_service_training_offloading_destroy.
 */
TEST_F (MLServiceTrainingOffloading, destroyInvalidParam1_n)
{
  int status;

  status = _ml_service_training_offloading_destroy (NULL);
  EXPECT_EQ (ML_ERROR_INVALID_PARAMETER, status);
}

/**
 * @brief Test _ml_service_training_offloading_set_path.
 */
TEST_F (MLServiceTrainingOffloading, setPathInvalidParam1_n)
{
  int status;

  ml_service_h service_h = NULL;
  ml_service_s *mls = NULL;
  const gchar *root_path = g_getenv ("MLAPI_SOURCE_ROOT_PATH");
  g_autofree gchar *file_path
      = g_build_filename (root_path, "tests", "test_models", "models", NULL);

  guint avail_port = get_available_port ();
  g_autofree gchar *receiver_config
      = prepare_test_config ("training_offloading_receiver.conf", avail_port);

  status = ml_service_new (receiver_config, &service_h);
  ASSERT_EQ (status, ML_ERROR_NONE);

  mls = (ml_service_s *) service_h;
  ASSERT_NE (nullptr, mls);

  status = _ml_service_training_offloading_set_path (mls, NULL);
  EXPECT_EQ (ML_ERROR_INVALID_PARAMETER, status);

  status = _ml_service_training_offloading_set_path (mls, file_path);
  EXPECT_EQ (ML_ERROR_NONE, status);

  status = ml_service_destroy (service_h);
  EXPECT_EQ (ML_ERROR_NONE, status);

  EXPECT_EQ (g_remove (receiver_config), 0);
}

/**
 * @brief Test _ml_service_training_offloading_start.
 */
TEST_F (MLServiceTrainingOffloading, startInvalidParam1_n)
{
  int status;
  ml_service_h receiver_h = NULL;
  ml_service_s *mls = NULL;
  const gchar *root_path = g_getenv ("MLAPI_SOURCE_ROOT_PATH");
  g_autofree gchar *file_path
      = g_build_filename (root_path, "tests", "test_models", "models", NULL);

  guint avail_port = get_available_port ();
  g_autofree gchar *receiver_config
      = prepare_test_config ("training_offloading_receiver.conf", avail_port);

  /* If you run the sender without running the receiver first, a connect error occurs in nns-edge. */
  status = ml_service_new (receiver_config, &receiver_h);
  EXPECT_EQ (status, ML_ERROR_NONE);

  mls = (ml_service_s *) receiver_h;
  ASSERT_NE (nullptr, mls);

  status = _ml_service_training_offloading_set_path (mls, file_path);
  EXPECT_EQ (ML_ERROR_NONE, status);

  status = _ml_service_training_offloading_start (mls);
  /* Not receiving data needed for training. */
  EXPECT_EQ (ML_ERROR_INVALID_PARAMETER, status);

  status = _ml_service_training_offloading_start (NULL);
  EXPECT_EQ (ML_ERROR_INVALID_PARAMETER, status);

  status = ml_service_destroy (receiver_h);
  EXPECT_EQ (ML_ERROR_NONE, status);

  EXPECT_EQ (g_remove (receiver_config), 0);
}

/**
 * @brief Test _ml_service_training_offloading_start.
 */
TEST_F (MLServiceTrainingOffloading, stopInvalidParam1_n)
{
  int status;
  ml_service_h receiver_h = NULL;
  ml_service_s *mls = NULL;
  const gchar *root_path = g_getenv ("MLAPI_SOURCE_ROOT_PATH");
  g_autofree gchar *file_path
      = g_build_filename (root_path, "tests", "test_models", "models", NULL);

  guint avail_port = get_available_port ();
  g_autofree gchar *receiver_config
      = prepare_test_config ("training_offloading_receiver.conf", avail_port);

  /* If you run the sender without running the receiver first, a connect error occurs in nns-edge. */
  status = ml_service_new (receiver_config, &receiver_h);
  EXPECT_EQ (status, ML_ERROR_NONE);

  mls = (ml_service_s *) receiver_h;
  ASSERT_NE (nullptr, mls);

  status = _ml_service_training_offloading_set_path (mls, file_path);
  EXPECT_EQ (ML_ERROR_NONE, status);

  /* not start */
  status = _ml_service_training_offloading_stop (mls);
  EXPECT_EQ (ML_ERROR_STREAMS_PIPE, status);

  status = ml_service_destroy (receiver_h);
  EXPECT_EQ (ML_ERROR_NONE, status);

  EXPECT_EQ (g_remove (receiver_config), 0);
}

/**
 * @brief Wait until the pipeline description registered under @a key is @a expected.
 */
static gboolean
_wait_for_registered_pipeline (const gchar *key, const gchar *expected)
{
  const gint64 deadline = g_get_monotonic_time () + 10 * G_TIME_SPAN_SECOND;

  do {
    g_autofree gchar *desc = NULL;

    if (ml_service_pipeline_get (key, &desc) == ML_ERROR_NONE
        && g_strcmp0 (desc, expected) == 0)
      return TRUE;
    g_usleep (10000);
  } while (g_get_monotonic_time () < deadline);

  return FALSE;
}

/**
 * @brief Send @a payload of @a len bytes, without a trailing NUL, to a training receiver as its pipeline and start the receiver.
 * @return The status of ml_service_start () on the receiver.
 */
static int
_start_receiver_with_raw_pipeline (gchar *payload, gsize len)
{
  int status;
  int start_status = ML_ERROR_UNKNOWN;
  ml_service_h receiver_h = NULL;
  ml_service_h sender_h = NULL;
  g_autofree gchar *expected = g_strndup (payload, len);
  g_autofree gchar *tmp_dir = g_dir_make_tmp ("ml_training_XXXXXX", NULL);
  guint avail_port = get_available_port ();
  g_autofree gchar *receiver_config
      = prepare_test_config ("training_offloading_receiver.conf", avail_port);
  g_autofree gchar *sender_config
      = prepare_test_config ("service_offloading_sender.conf", avail_port);

  EXPECT_NE (tmp_dir, nullptr);

  status = ml_service_new (receiver_config, &receiver_h);
  EXPECT_EQ (status, ML_ERROR_NONE);
  if (receiver_h) {
    status = ml_service_set_information (receiver_h, "path", tmp_dir);
    EXPECT_EQ (status, ML_ERROR_NONE);

    /* The sender connects on creation, so the receiver must exist first. */
    status = ml_service_new (sender_config, &sender_h);
    EXPECT_EQ (status, ML_ERROR_NONE);
  }

  if (sender_h) {
    status = _ml_service_offloading_request_raw (
        sender_h, "pipeline_registration_raw", payload, len);
    EXPECT_EQ (status, ML_ERROR_NONE);

    /* The receiver keeps the payload before it registers the pipeline. */
    EXPECT_TRUE (_wait_for_registered_pipeline ("pipeline_registration_test_key", expected));

    start_status = ml_service_start (receiver_h);
    if (start_status == ML_ERROR_NONE) {
      status = ml_service_stop (receiver_h);
      EXPECT_EQ (status, ML_ERROR_NONE);
    }

    status = ml_service_pipeline_delete ("pipeline_registration_test_key");
    EXPECT_EQ (status, ML_ERROR_NONE);

    status = ml_service_destroy (sender_h);
    EXPECT_EQ (status, ML_ERROR_NONE);
  }

  if (receiver_h) {
    status = ml_service_destroy (receiver_h);
    EXPECT_EQ (status, ML_ERROR_NONE);
  }

  if (tmp_dir) {
    EXPECT_EQ (g_rmdir (tmp_dir), 0);
  }
  EXPECT_EQ (g_remove (receiver_config), 0);
  EXPECT_EQ (g_remove (sender_config), 0);

  return start_status;
}

/**
 * @brief A training receiver gets its pipeline JSON with no trailing NUL.
 */
TEST_F (MLServiceTrainingOffloading, receivePipelineRawNoNul)
{
  /* 56 bytes: a payload of 16n+8 bytes leaves no slack in its heap chunk, so the byte after it is not NUL. */
  gchar pipeline_json[] = "{\"pipeline\": {\"description\": \"videotestsrc ! fakesink\"}}";

  ASSERT_EQ (strlen (pipeline_json), 56U);
  EXPECT_EQ (_start_receiver_with_raw_pipeline (pipeline_json, strlen (pipeline_json)),
      ML_ERROR_NONE);
}

/**
 * @brief A training receiver gets a pipeline description that is not JSON.
 */
TEST_F (MLServiceTrainingOffloading, receivePipelineRawInvalidJson_n)
{
  gchar pipeline_desc[] = "fakesrc ! tee ! fakesink";

  ASSERT_EQ (strlen (pipeline_desc), 24U);
  EXPECT_EQ (_start_receiver_with_raw_pipeline (pipeline_desc, strlen (pipeline_desc)),
      ML_ERROR_INVALID_PARAMETER);
}

/**
 * @brief A training sender gets a reply with a model it cannot save.
 * @note The error message must name the service key, not print the binary model as a string.
 */
TEST_F (MLServiceTrainingOffloading, receiveReplyInvalidPath_n)
{
  int status;
  ml_service_h receiver_h = NULL;
  ml_service_h sender_h = NULL;
  gchar model_data[] = "offloading trained model\x01\x02\x03";
  gchar pipeline_json[] = "{\"pipeline\": {\"description\": \"videotestsrc ! fakesink\"}}";
  g_autofree gchar *save_dir = g_dir_make_tmp ("ml_training_XXXXXX", NULL);
  guint avail_port = get_available_port ();
  g_autofree gchar *receiver_config
      = prepare_test_config ("training_offloading_receiver.conf", avail_port);
  g_autofree gchar *sender_config
      = prepare_test_config ("training_offloading_sender.conf", avail_port);

  ASSERT_NE (save_dir, nullptr);

  status = ml_service_new (receiver_config, &receiver_h);
  EXPECT_EQ (status, ML_ERROR_NONE);
  if (receiver_h) {
    /* The sender connects on creation, so the receiver must exist first. */
    status = ml_service_new (sender_config, &sender_h);
    EXPECT_EQ (status, ML_ERROR_NONE);
  }

  if (sender_h) {
    /* The sender cannot save the model once the directory is gone. */
    status = ml_service_set_information (sender_h, "path", save_dir);
    EXPECT_EQ (status, ML_ERROR_NONE);
    EXPECT_EQ (g_rmdir (save_dir), 0);

    /* The receiver can reply once it has received data from the sender. */
    status = _ml_service_offloading_request_raw (
        sender_h, "service_3", pipeline_json, strlen (pipeline_json));
    EXPECT_EQ (status, ML_ERROR_NONE);
    EXPECT_TRUE (_wait_for_registered_pipeline ("pipeline_registration_key", pipeline_json));

    _error_track_start ();
    status = _ml_service_offloading_request_raw (
        receiver_h, "service_1", model_data, strlen (model_data));
    EXPECT_EQ (status, ML_ERROR_NONE);

    EXPECT_TRUE (_wait_for_error_report (
        "Failed to register the received model, service key is 'trained_model_registration_key'."));
    EXPECT_EQ (_error_track_count (NULL, "offloading trained model"), 0U);
    _error_track_stop ();

    status = ml_service_pipeline_delete ("pipeline_registration_key");
    EXPECT_EQ (status, ML_ERROR_NONE);

    status = ml_service_destroy (sender_h);
    EXPECT_EQ (status, ML_ERROR_NONE);
  } else {
    g_rmdir (save_dir);
  }

  if (receiver_h) {
    status = ml_service_destroy (receiver_h);
    EXPECT_EQ (status, ML_ERROR_NONE);
  }

  EXPECT_EQ (g_remove (receiver_config), 0);
  EXPECT_EQ (g_remove (sender_config), 0);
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

  _ml_initialize_gstreamer ();

  /* ignore tizen feature status while running the testcases */
  set_feature_state (ML_FEATURE, SUPPORTED);
  set_feature_state (ML_FEATURE_INFERENCE, SUPPORTED);
  set_feature_state (ML_FEATURE_SERVICE, SUPPORTED);

  try {
    result = RUN_ALL_TESTS ();
  } catch (...) {
    g_warning ("catch `testing::internal::GoogleTestFailureException`");
  }

  set_feature_state (ML_FEATURE, NOT_CHECKED_YET);
  set_feature_state (ML_FEATURE_INFERENCE, NOT_CHECKED_YET);
  set_feature_state (ML_FEATURE_SERVICE, NOT_CHECKED_YET);

  return result;
}
