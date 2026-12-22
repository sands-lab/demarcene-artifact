CC      ?= cc
CFLAGS  ?= -O2 -g
CFLAGS  += -Wall -Wextra -Wno-unused-parameter -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64 -pthread

FUSE_PKG    := $(shell pkg-config --exists fuse3 2>/dev/null && echo fuse3)
ifeq ($(FUSE_PKG),fuse3)
FUSE_CFLAGS := $(shell pkg-config --cflags fuse3)
FUSE_LIBS   := $(shell pkg-config --libs fuse3)
else
FUSE_CFLAGS := -I/usr/include/fuse3 -D_FILE_OFFSET_BITS=64
FUSE_LIBS   := -lfuse3
endif

all: fs_bin

fs_bin: fs.c
	$(CC) $(CFLAGS) $(FUSE_CFLAGS) -o $@ fs.c $(FUSE_LIBS) -pthread

clean:
	rm -f fs_bin

.PHONY: all clean
