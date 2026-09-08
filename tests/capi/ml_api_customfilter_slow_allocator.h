/**
 * SPDX-License-Identifier: Apache-2.0
 */
/**
 * @file        ml_api_customfilter_slow_allocator.h
 * @date        15 Dec 2026
 * @brief       Control block of the custom filter for the ML API unittests.
 * @see         https://github.com/nnstreamer/api
 * @author      MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug         No known bugs
 *
 * A test opens the filter library with GModule and looks this block up by
 * name to hold an invoke inside the filter and to count what the filter did.
 */

#ifndef __ML_API_CUSTOMFILTER_SLOW_ALLOCATOR_H__
#define __ML_API_CUSTOMFILTER_SLOW_ALLOCATOR_H__

#include <glib.h>

#define SLOW_ALLOCATOR_CONTROL_SYMBOL "ml_api_slow_allocator_control"

/**
 * @brief State shared by every instance of the filter in the process.
 * @note Read and write the fields with the g_atomic_int functions.
 */
typedef struct
{
  gint hold;      /**< nonzero keeps an invoke in the filter, for 20 seconds at most */
  gint entered;   /**< invokes that have reached the filter */
  gint allocated; /**< output buffers the filter has handed out */
  gint reclaimed; /**< output buffers the filter has taken back */
} slow_allocator_control_s;

#endif /* __ML_API_CUSTOMFILTER_SLOW_ALLOCATOR_H__ */
