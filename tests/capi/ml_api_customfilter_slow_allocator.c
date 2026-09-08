/**
 * SPDX-License-Identifier: Apache-2.0
 */
/**
 * @file        ml_api_customfilter_slow_allocator.c
 * @date        4 Sep 2026
 * @brief       Custom filter for the ML API unittests.
 * @see         https://github.com/nnstreamer/api
 * @author      MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug         No known bugs
 *
 * This copies the input into a buffer that the filter itself allocates, so a
 * single-shot handle using it takes the "allocate_in_invoke" path. A test can
 * hold an invoke inside the filter for as long as it needs, which lets it time
 * the invoke out and decide when the invoke thread comes back, and can count
 * the buffers handed out and taken back. See the control block in the header.
 */

#include <string.h>
#include <glib.h>
#include <tensor_filter_custom.h>
#include <nnstreamer_plugin_api.h>
#include <nnstreamer_util.h>

#include "ml_api_customfilter_slow_allocator.h"

#define HOLD_LIMIT_USEC (20 * G_USEC_PER_SEC)
#define HOLD_POLL_USEC (1000U)

/**
 * @brief Control block that the tests look up by SLOW_ALLOCATOR_CONTROL_SYMBOL
 */
slow_allocator_control_s ml_api_slow_allocator_control = { 0 };

/**
 * @brief init callback of tensor_filter custom
 */
static void *
pt_init (const GstTensorFilterProperties * prop)
{
  UNUSED (prop);
  return g_new0 (guint, 1);
}

/**
 * @brief exit callback of tensor_filter custom
 */
static void
pt_exit (void *private_data, const GstTensorFilterProperties * prop)
{
  UNUSED (prop);
  g_free (private_data);
}

/**
 * @brief setInputDimension callback of tensor_filter custom
 */
static int
set_inputDim (void *private_data, const GstTensorFilterProperties * prop,
    const GstTensorsInfo * in_info, GstTensorsInfo * out_info)
{
  UNUSED (private_data);
  UNUSED (prop);

  gst_tensors_info_copy (out_info, in_info);
  return 0;
}

/**
 * @brief allocate-invoke callback of tensor_filter custom
 */
static int
pt_allocate_invoke (void *private_data, const GstTensorFilterProperties * prop,
    const GstTensorMemory * input, GstTensorMemory * output)
{
  slow_allocator_control_s *ctl = &ml_api_slow_allocator_control;
  GstTensorsInfo *out_meta, *in_meta;
  gint64 hold_end;
  guint i;
  UNUSED (private_data);

  if (prop->input_meta.num_tensors != prop->output_meta.num_tensors)
    return -1;

  out_meta = (GstTensorsInfo *) & prop->output_meta;
  in_meta = (GstTensorsInfo *) & prop->input_meta;

  g_atomic_int_inc (&ctl->entered);

  /* bounded, so a test that fails halfway cannot leave the invoke thread here */
  hold_end = g_get_monotonic_time () + HOLD_LIMIT_USEC;
  while (g_atomic_int_get (&ctl->hold) && g_get_monotonic_time () < hold_end)
    g_usleep (HOLD_POLL_USEC);

  for (i = 0; i < out_meta->num_tensors; i++) {
    GstTensorInfo *_out = gst_tensors_info_get_nth_info (out_meta, i);
    GstTensorInfo *_in = gst_tensors_info_get_nth_info (in_meta, i);
    gsize size = gst_tensor_info_get_size (_out);
    gsize in_size = gst_tensor_info_get_size (_in);

    output[i].data = g_malloc (size);
    memcpy (output[i].data, input[i].data, MIN (size, in_size));
    g_atomic_int_inc (&ctl->allocated);
  }

  return 0;
}

/**
 * @brief destroy-notify callback of tensor_filter custom
 */
static void
pt_destroy_notify (void *data)
{
  if (data)
    g_atomic_int_inc (&ml_api_slow_allocator_control.reclaimed);

  g_free (data);
}

/**
 * @brief tensor_filter custom subplugin definition
 */
static NNStreamer_custom_class NNStreamer_custom_body = {
  .initfunc = pt_init,
  .exitfunc = pt_exit,
  .setInputDim = set_inputDim,
  .allocate_invoke = pt_allocate_invoke,
  .destroy_notify = pt_destroy_notify,
};

/* The dyn-loaded object */
NNStreamer_custom_class *NNStreamer_custom = &NNStreamer_custom_body;
