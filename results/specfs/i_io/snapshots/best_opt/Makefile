CC      ?= cc
FUSE_CFLAGS := $(shell pkg-config --cflags fuse3 2>/dev/null || echo -I/usr/include/fuse3)
FUSE_LIBS   := $(shell pkg-config --libs fuse3 2>/dev/null || echo -lfuse3)
FUSE_VER    := $(shell pkg-config --modversion fuse3 2>/dev/null)
FUSE_MINOR  := $(word 2,$(subst ., ,$(FUSE_VER)))
CFLAGS  ?= -O2 -g
CFLAGS  += -Wall -Wextra -Wno-unused-parameter -std=gnu11 -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64 \
           -DMFS_FUSE_MINOR=$(if $(FUSE_MINOR),$(FUSE_MINOR),0) $(FUSE_CFLAGS)
LDLIBS  += $(FUSE_LIBS) -lpthread

all: fs_bin

fs_bin: fs.c
	$(CC) $(CFLAGS) -o $@ fs.c $(LDLIBS)

clean:
	rm -f fs_bin

.PHONY: all clean
