/*
 * denfile.h
 *
 * Routines to read and write .den files.
 * See the file dencopy.c for sample usage.
 */

/*
 * read_den
 *
 * Load density data from a file.  Return an array of bytes on success, or
 * NULL on failure.  The array dimensions are stored in xptr, yptr and zptr.
 */

unsigned char*
read_den(
    char* filename,		/* name of file containing data */
    int* xptr, int* yptr, int* zptr/* volume dimensions (output parameters) */
);


/*
 * write_den
 *
 * Write an array of volume data to a .den file.  Return 1 on success,
 * 0 on failure.
 */

int
write_den(
    char* filename,		/* name of file to create */
    unsigned char* data,	/* volume data */
    int xlen, int ylen, int zlen	/* volume dimensions */
);

/*
 * read_bytes
 *
 * Read data from a file.  The data is assumed to be a sequence of bytes,
 * so no byte-swapping is needed.  If the read request is a large one then
 * it is broken up into chunks so the user can interrupt.
 *
 * Return value is 1 if the read was succesful or 0 if there was a read
 * error or the full number of bytes could not be read.
 */
int
read_bytes(
	int fd,		/* file descriptor to read from */
	char* buf,	/* memory in which to store data */
	int bytecount	/* number of bytes to read */
);

/*
 * read_shorts
 *
 * Read data from a file.  The data is assumed to be a sequence of shorts,
 * and byte-swapping is performed if requested.  If the read request is a
 * large one then it is broken up into chunks so the user can interrupt.
 *
 * Return value is 1 if the read was succesful or 0 if there was a read
 * error or the full number of shorts could not be read.
 */
int
read_shorts(
	int fd,		/* file descriptor to read from */
	short* sbuf,	/* memory in which to store data */
	int shortcount,	/* number of shorts to read */
	int swap	/* if nonzero then swap bytes */
);

/*
 * read_words
 *
 * Read data from a file.  The data is assumed to be a sequence of words,
 * and byte-swapping is performed if requested.  If the read request is a
 * large one then it is broken up into chunks so the user can interrupt.
 *
 * Return value is 1 if the read was succesful or 0 if there was a read
 * error or the full number of words could not be read.
 */
int
read_words(
	int fd,		/* file descriptor to read from */
	int* wbuf,	/* memory in which to store data */
	int wordcount,	/* number of words to read */
	int swap	/* if nonzero then swap bytes */
);

/*
 * write_bytes
 *
 * Write data to a file.  If the write request is a large one then
 * it is broken up into chunks so the user can interrupt.
 *
 * Return value is 1 if the write was succesful or 0 if there was an error.
 */
int
write_bytes(
	int fd,		/* file descriptor to write to */
	char* buf,	/* memory containing data */
	int bytecount	/* number of bytes to write */
);
