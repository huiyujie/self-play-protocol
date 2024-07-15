#pragma once

#if defined(SELFPPCORE_WINDLL) && (_WIN32)
#ifdef SELFPPCORE_WINDLL_EXPORTS
#define SELFPPCORE_API __declspec(dllexport)
#else
#define SELFPPCORE_API __declspec(dllimport)
#endif
#else
#define SELFPPCORE_API
#endif
