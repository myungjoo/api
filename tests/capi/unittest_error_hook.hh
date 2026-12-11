/**
 * SPDX-License-Identifier: Apache-2.0
 *
 * @file        unittest_error_hook.hh
 * @date        26 Dec 2026
 * @brief       Overrides shared by the ML Service unit tests: lookup of the overridden symbol and recording of the messages given to _ml_error_report_ ().
 * @see         https://github.com/nnstreamer/api
 * @author      MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug         No known bugs
 * @note        Include it in one source file of a test binary only.
 */
#ifndef __ML_API_UNITTEST_ERROR_HOOK_HH__
#define __ML_API_UNITTEST_ERROR_HOOK_HH__

#include <dlfcn.h>
#include <glib.h>
#include <stdarg.h>
#include <string.h>

/**
 * @brief Get the next definition of a symbol that this test binary overrides.
 */
static inline gpointer
_get_next_symbol (const gchar *name)
{
  gpointer sym = dlsym (RTLD_NEXT, name);

  if (!sym)
    g_error ("Cannot find the symbol %s.", name);

  return sym;
}

/**
 * @brief Guards error_track.
 */
static GMutex error_track_lock;

/**
 * @brief Messages given to _ml_error_report_ () while recording, NULL otherwise.
 */
static GPtrArray *error_track = NULL;

/**
 * @brief Override of _ml_error_report_ () that records each message.
 */
extern "C" void
_ml_error_report_ (const char *fmt, ...)
{
  static auto next_fn
      = (void (*) (const char *, ...)) _get_next_symbol ("_ml_error_report_");
  va_list args;
  gchar *msg;

  va_start (args, fmt);
  msg = g_strdup_vprintf (fmt, args);
  va_end (args);

  g_mutex_lock (&error_track_lock);
  if (error_track)
    g_ptr_array_add (error_track, g_strdup (msg));
  g_mutex_unlock (&error_track_lock);

  next_fn ("%s", msg);
  g_free (msg);
}

/**
 * @brief Start recording the messages of _ml_error_report_ ().
 */
static inline void
_error_track_start (void)
{
  g_mutex_lock (&error_track_lock);
  g_clear_pointer (&error_track, g_ptr_array_unref);
  error_track = g_ptr_array_new_with_free_func (g_free);
  g_mutex_unlock (&error_track_lock);
}

/**
 * @brief Stop recording the messages of _ml_error_report_ ().
 */
static inline void
_error_track_stop (void)
{
  GPtrArray *messages;

  g_mutex_lock (&error_track_lock);
  messages = error_track;
  error_track = NULL;
  g_mutex_unlock (&error_track_lock);

  if (messages)
    g_ptr_array_unref (messages);
}

/**
 * @brief Count the recorded messages that end with @a suffix, or that contain @a text if @a suffix is NULL.
 */
static inline guint
_error_track_count (const gchar *suffix, const gchar *text)
{
  guint i, count = 0U;

  g_mutex_lock (&error_track_lock);
  for (i = 0; error_track && i < error_track->len; i++) {
    const gchar *msg = (const gchar *) g_ptr_array_index (error_track, i);

    if (suffix ? g_str_has_suffix (msg, suffix) : (strstr (msg, text) != NULL))
      count++;
  }
  g_mutex_unlock (&error_track_lock);

  return count;
}

/**
 * @brief Wait until a recorded message ends with @a suffix.
 */
static inline gboolean
_wait_for_error_report (const gchar *suffix)
{
  const gint64 deadline = g_get_monotonic_time () + 10 * G_TIME_SPAN_SECOND;

  do {
    if (_error_track_count (suffix, NULL) > 0U)
      return TRUE;
    g_usleep (10000);
  } while (g_get_monotonic_time () < deadline);

  return FALSE;
}

#endif /* __ML_API_UNITTEST_ERROR_HOOK_HH__ */
