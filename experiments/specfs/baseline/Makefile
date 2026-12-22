CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra -pthread

ifeq ($(shell pkg-config --exists fuse3 && echo yes),yes)
  FUSE_CFLAGS := -DFUSE_USE_VERSION=31 $(shell pkg-config --cflags fuse3)
  FUSE_LIBS   := $(shell pkg-config --libs fuse3)
else
  FUSE_CFLAGS := -DFUSE_USE_VERSION=26 $(shell pkg-config --cflags fuse)
  FUSE_LIBS   := $(shell pkg-config --libs fuse)
endif

.PHONY: all clean

all: null_fuse

null_fuse: null_fuse.c
	$(CC) $(CFLAGS) $(FUSE_CFLAGS) -o $@ $< $(FUSE_LIBS)

clean:
	rm -f null_fuse
