#define NPY_NO_DEPRECATED_API NPY_1_19_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>
#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif

static npy_intp reflect_index_cpu(npy_intp x, npy_intp length)
{
    npy_intp period = 2 * length;
    npy_intp mod = (2 * x + 1) % (2 * period);
    if (mod < 0) mod += 2 * period;
    return (mod >= period ? 2 * period - mod : mod) / 2;
}

/*
 * Valid FIR convolution for the layout used by dtcwt.numpy.lowlevel.
 * Keeping this kernel independent of the extension/padding logic lets the
 * existing implementations retain their exact boundary semantics.
 */
static PyObject *valid_convolve(PyObject *self, PyObject *args)
{
    PyObject *x_obj, *h_obj;
    PyArrayObject *x = NULL, *h = NULL, *out = NULL;
    npy_intp rows, cols, taps, out_rows, dims[2];
    int typenum;

    if (!PyArg_ParseTuple(args, "OO:valid_convolve", &x_obj, &h_obj))
        return NULL;

    x = (PyArrayObject *)PyArray_FROM_OTF(x_obj, NPY_NOTYPE,
        NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ENSUREARRAY);
    h = (PyArrayObject *)PyArray_FROM_OTF(h_obj, NPY_NOTYPE,
        NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ENSUREARRAY);
    if (!x || !h) goto fail;
    if (PyArray_NDIM(x) != 2 || PyArray_NDIM(h) != 1) {
        PyErr_SetString(PyExc_ValueError, "valid_convolve expects a 2-D array and a 1-D filter");
        goto fail;
    }

    rows = PyArray_DIM(x, 0);
    cols = PyArray_DIM(x, 1);
    taps = PyArray_DIM(h, 0);
    if (rows < taps || taps == 0) {
        PyErr_SetString(PyExc_ValueError, "input must be at least as long as the filter");
        goto fail;
    }
    if (PyArray_TYPE(x) != PyArray_TYPE(h)) {
        PyErr_SetString(PyExc_TypeError, "input and filter must have the same dtype");
        goto fail;
    }
    typenum = PyArray_TYPE(x);
    if (typenum != NPY_FLOAT32 && typenum != NPY_FLOAT64) {
        PyErr_SetString(PyExc_TypeError, "native convolution supports float32 and float64");
        goto fail;
    }

    out_rows = rows - taps + 1;
    dims[0] = out_rows;
    dims[1] = cols;
    out = (PyArrayObject *)PyArray_SimpleNew(2, dims, typenum);
    if (!out) goto fail;

    /* Release the GIL while doing the O(rows * cols * taps) work. */
    Py_BEGIN_ALLOW_THREADS
    if (typenum == NPY_FLOAT32) {
        const float *xp = (const float *)PyArray_DATA(x);
        const float *hp = (const float *)PyArray_DATA(h);
        float *yp = (float *)PyArray_DATA(out);
        npy_intp i, j, k;
        for (i = 0; i < out_rows * cols; ++i) yp[i] = 0.0f;
        for (k = 0; k < taps; ++k)
            for (i = 0; i < out_rows; ++i) {
                const float hvalue = hp[taps - 1 - k];
                npy_intp base = i * cols;
                j = 0;
#if defined(__AVX2__) || defined(_M_AVX2)
                const __m256 hv = _mm256_set1_ps(hvalue);
                for (; j + 8 <= cols; j += 8) {
                    __m256 yv = _mm256_loadu_ps(yp + base + j);
                    const __m256 xv = _mm256_loadu_ps(xp + (i + k) * cols + j);
                    _mm256_storeu_ps(yp + base + j, _mm256_add_ps(yv, _mm256_mul_ps(xv, hv)));
                }
#endif
                for (; j < cols; ++j)
                    yp[base + j] += xp[(i + k) * cols + j] * hvalue;
            }
    } else {
        const double *xp = (const double *)PyArray_DATA(x);
        const double *hp = (const double *)PyArray_DATA(h);
        double *yp = (double *)PyArray_DATA(out);
        npy_intp i, j, k;
        for (i = 0; i < out_rows * cols; ++i) yp[i] = 0.0;
        for (k = 0; k < taps; ++k)
            for (i = 0; i < out_rows; ++i) {
                const double hvalue = hp[taps - 1 - k];
                npy_intp base = i * cols;
                j = 0;
#if defined(__AVX2__) || defined(_M_AVX2)
                const __m256d hv = _mm256_set1_pd(hvalue);
                for (; j + 4 <= cols; j += 4) {
                    __m256d yv = _mm256_loadu_pd(yp + base + j);
                    const __m256d xv = _mm256_loadu_pd(xp + (i + k) * cols + j);
                    _mm256_storeu_pd(yp + base + j, _mm256_add_pd(yv, _mm256_mul_pd(xv, hv)));
                }
#endif
                for (; j < cols; ++j)
                    yp[base + j] += xp[(i + k) * cols + j] * hvalue;
            }
    }
    Py_END_ALLOW_THREADS

    Py_DECREF(x);
    Py_DECREF(h);
    return (PyObject *)out;

fail:
    Py_XDECREF(x);
    Py_XDECREF(h);
    Py_XDECREF(out);
    return NULL;
}

static int native_filter_inputs(PyObject *x_obj, PyObject *ha_obj, PyObject *hb_obj,
                                PyArrayObject **x_out, PyArrayObject **ha_out,
                                PyArrayObject **hb_out, npy_intp *rows,
                                npy_intp *cols, npy_intp *taps) {
    *x_out = (PyArrayObject *)PyArray_FROM_OTF(x_obj, NPY_NOTYPE,
        NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ENSUREARRAY);
    *ha_out = (PyArrayObject *)PyArray_FROM_OTF(ha_obj, NPY_NOTYPE,
        NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ENSUREARRAY);
    *hb_out = (PyArrayObject *)PyArray_FROM_OTF(hb_obj, NPY_NOTYPE,
        NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ENSUREARRAY);
    if (!*x_out || !*ha_out || !*hb_out) return 0;
    if (PyArray_NDIM(*x_out) != 2 || PyArray_SIZE(*ha_out) != PyArray_SIZE(*hb_out)) {
        PyErr_SetString(PyExc_ValueError, "invalid filter input dimensions");
        return 0;
    }
    *rows = PyArray_DIM(*x_out, 0);
    *cols = PyArray_DIM(*x_out, 1);
    *taps = PyArray_SIZE(*ha_out);
    if (*taps == 0 || *taps % 2 || PyArray_TYPE(*x_out) != PyArray_TYPE(*ha_out) ||
        (PyArray_TYPE(*x_out) != NPY_FLOAT32 && PyArray_TYPE(*x_out) != NPY_FLOAT64)) {
        PyErr_SetString(PyExc_TypeError, "native filters require equal even float filters");
        return 0;
    }
    return 1;
}

static PyObject *coldfilt_native(PyObject *self, PyObject *args) {
    PyObject *x_obj, *ha_obj, *hb_obj;
    int positive;
    PyArrayObject *x = NULL, *ha = NULL, *hb = NULL, *out = NULL;
    npy_intp rows, cols, taps, dims[2];
    if (!PyArg_ParseTuple(args, "OOOp:coldfilt", &x_obj, &ha_obj, &hb_obj, &positive)) return NULL;
    if (!native_filter_inputs(x_obj, ha_obj, hb_obj, &x, &ha, &hb, &rows, &cols, &taps)) goto fail;
    if (rows % 4) { PyErr_SetString(PyExc_ValueError, "input rows must be a multiple of 4"); goto fail; }
    dims[0] = rows / 2; dims[1] = cols;
    out = (PyArrayObject *)PyArray_SimpleNew(2, dims, PyArray_TYPE(x));
    if (!out) goto fail;
    Py_BEGIN_ALLOW_THREADS
    if (PyArray_TYPE(x) == NPY_FLOAT32) {
        const float *xp = PyArray_DATA(x), *ap = PyArray_DATA(ha), *bp = PyArray_DATA(hb);
        float *yp = PyArray_DATA(out); const npy_intp half = taps / 2;
        for (npy_intp q = 0; q < rows / 4; ++q) for (npy_intp c = 0; c < cols; ++c) {
            float ya = 0, yb = 0;
            for (npy_intp k = 0; k < half; ++k) {
                npy_intp r = 4 * (q + k), rev = 2 * (half - 1 - k);
                ya += xp[reflect_index_cpu(r + 4 - taps, rows) * cols + c] * ap[rev];
                ya += xp[reflect_index_cpu(r + 2 - taps, rows) * cols + c] * ap[rev + 1];
                yb += xp[reflect_index_cpu(r + 5 - taps, rows) * cols + c] * bp[rev];
                yb += xp[reflect_index_cpu(r + 3 - taps, rows) * cols + c] * bp[rev + 1];
            }
            npy_intp o = 2 * q + (positive ? 0 : 1); yp[o * cols + c] = ya;
            o = 2 * q + (positive ? 1 : 0); yp[o * cols + c] = yb;
        }
    } else {
        const double *xp = PyArray_DATA(x), *ap = PyArray_DATA(ha), *bp = PyArray_DATA(hb);
        double *yp = PyArray_DATA(out); const npy_intp half = taps / 2;
        for (npy_intp q = 0; q < rows / 4; ++q) for (npy_intp c = 0; c < cols; ++c) {
            double ya = 0, yb = 0;
            for (npy_intp k = 0; k < half; ++k) {
                npy_intp r = 4 * (q + k), rev = 2 * (half - 1 - k);
                ya += xp[reflect_index_cpu(r + 4 - taps, rows) * cols + c] * ap[rev];
                ya += xp[reflect_index_cpu(r + 2 - taps, rows) * cols + c] * ap[rev + 1];
                yb += xp[reflect_index_cpu(r + 5 - taps, rows) * cols + c] * bp[rev];
                yb += xp[reflect_index_cpu(r + 3 - taps, rows) * cols + c] * bp[rev + 1];
            }
            npy_intp o = 2 * q + (positive ? 0 : 1); yp[o * cols + c] = ya;
            o = 2 * q + (positive ? 1 : 0); yp[o * cols + c] = yb;
        }
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(x); Py_DECREF(ha); Py_DECREF(hb); return (PyObject *)out;
fail: Py_XDECREF(x); Py_XDECREF(ha); Py_XDECREF(hb); Py_XDECREF(out); return NULL;
}

static PyObject *colifilt_native(PyObject *self, PyObject *args) {
    PyObject *x_obj, *ha_obj, *hb_obj;
    int positive;
    PyArrayObject *x = NULL, *ha = NULL, *hb = NULL, *out = NULL;
    npy_intp rows, cols, taps, dims[2];
    if (!PyArg_ParseTuple(args, "OOOp:colifilt", &x_obj, &ha_obj, &hb_obj, &positive)) return NULL;
    if (!native_filter_inputs(x_obj, ha_obj, hb_obj, &x, &ha, &hb, &rows, &cols, &taps)) goto fail;
    if (rows % 2) { PyErr_SetString(PyExc_ValueError, "input rows must be a multiple of 2"); goto fail; }
    dims[0] = rows * 2; dims[1] = cols;
    out = (PyArrayObject *)PyArray_SimpleNew(2, dims, PyArray_TYPE(x));
    if (!out) goto fail;
    Py_BEGIN_ALLOW_THREADS
    if (PyArray_TYPE(x) == NPY_FLOAT32) {
        const float *xp = PyArray_DATA(x), *ap = PyArray_DATA(ha), *bp = PyArray_DATA(hb);
        float *yp = PyArray_DATA(out); const npy_intp half = taps / 2;
        for (npy_intp q = 0; q < rows * 2; ++q) for (npy_intp c = 0; c < cols; ++c) {
            npy_intp slot = q & 3, band = q / 4, m2 = half;
            npy_intp start = (m2 & 1) ? 2 : 3, delta, offset = 0;
            const float *fp;
            if (!(m2 & 1)) {
                if (slot == 0) { delta = positive ? -1 : 0; offset = -2; fp = ap + 1; }
                if (slot == 1) { delta = positive ? 0 : -1; offset = -2; fp = bp + 1; }
                if (slot == 2) { delta = positive ? -1 : 0; fp = ap; }
                if (slot == 3) { delta = positive ? 0 : -1; fp = bp; }
            } else {
                if (slot == 0) { delta = positive ? -1 : 0; fp = ap; }
                if (slot == 1) { delta = positive ? 0 : -1; fp = bp; }
                if (slot == 2) { delta = positive ? -1 : 0; fp = ap + 1; }
                if (slot == 3) { delta = positive ? 0 : -1; fp = bp + 1; }
            }
            float sum = 0;
            for (npy_intp k = 0; k < half; ++k) {
                npy_intp source = start + 2 * (band + k) + delta + offset - m2;
                sum += xp[reflect_index_cpu(source, rows) * cols + c] * fp[2 * (half - 1 - k)];
            }
            yp[q * cols + c] = sum;
        }
    } else {
        const double *xp = PyArray_DATA(x), *ap = PyArray_DATA(ha), *bp = PyArray_DATA(hb);
        double *yp = PyArray_DATA(out); const npy_intp half = taps / 2;
        for (npy_intp q = 0; q < rows * 2; ++q) for (npy_intp c = 0; c < cols; ++c) {
            npy_intp slot = q & 3, band = q / 4, m2 = half;
            npy_intp start = (m2 & 1) ? 2 : 3, delta, offset = 0;
            const double *fp;
            if (!(m2 & 1)) {
                if (slot == 0) { delta = positive ? -1 : 0; offset = -2; fp = ap + 1; }
                if (slot == 1) { delta = positive ? 0 : -1; offset = -2; fp = bp + 1; }
                if (slot == 2) { delta = positive ? -1 : 0; fp = ap; }
                if (slot == 3) { delta = positive ? 0 : -1; fp = bp; }
            } else {
                if (slot == 0) { delta = positive ? -1 : 0; fp = ap; }
                if (slot == 1) { delta = positive ? 0 : -1; fp = bp; }
                if (slot == 2) { delta = positive ? -1 : 0; fp = ap + 1; }
                if (slot == 3) { delta = positive ? 0 : -1; fp = bp + 1; }
            }
            double sum = 0;
            for (npy_intp k = 0; k < half; ++k) {
                npy_intp source = start + 2 * (band + k) + delta + offset - m2;
                sum += xp[reflect_index_cpu(source, rows) * cols + c] * fp[2 * (half - 1 - k)];
            }
            yp[q * cols + c] = sum;
        }
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(x); Py_DECREF(ha); Py_DECREF(hb); return (PyObject *)out;
fail: Py_XDECREF(x); Py_XDECREF(ha); Py_XDECREF(hb); Py_XDECREF(out); return NULL;
}

static PyMethodDef methods[] = {
    {"valid_convolve", valid_convolve, METH_VARARGS,
     "Compute valid convolution over the first axis of a 2-D array."},
    {"coldfilt", coldfilt_native, METH_VARARGS,
     "Fused decimating filter."},
    {"colifilt", colifilt_native, METH_VARARGS,
     "Fused interpolating filter."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__native(void)
{
    import_array();
    return PyModule_Create(&module);
}
