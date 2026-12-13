"""Run the ID card verifier on a file or directory with persistent GPU workers."""
import argparse
import fcntl
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff', '.pdf'}
VERIFIER = None
OPTIONS = None


def init_worker(cpu_threads, model_path, options):
    global VERIFIER, OPTIONS
    sys.stdout = sys.stderr
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(cpu_threads)
    import cv2
    import torch
    from verification import BEST_MODEL_PATH, IDCardVerifier

    cv2.setNumThreads(cpu_threads)
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    torch.cuda.set_device(0)
    # Serialize initialization so first-run EasyOCR downloads cannot race.
    cache = Path(os.environ.get('EASYOCR_MODULE_PATH', str(Path.home() / '.EasyOCR')))
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / '.idcard-init.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        VERIFIER = IDCardVerifier(model_path=model_path or BEST_MODEL_PATH, gpu=True)
    OPTIONS = options


def process_one(image_path, relative):
    import torch
    from verification import PdfPasswordError

    start = time.perf_counter()
    result = {'image': relative}
    try:
        if Path(image_path).suffix.lower() not in EXTENSIONS:
            return {**result, 'status': 'error', 'error_type': 'UnsupportedFileType',
                    'processing_time_sec': 0}
        kwargs, full_report = OPTIONS
        data = Path(image_path).read_bytes()
        if not data:
            raise ValueError('Empty input')
        with torch.inference_mode():
            report, _ = VERIFIER.process(data, **kwargs)
        torch.cuda.synchronize()
        document = report['document']
        fields = report['extracted_fields']
        result.update({
            'status': 'no_card' if document['type'] == 'none' else 'ok',
            'document_type': document['type'],
            'confidence': document['confidence'],
            'source': report['source'],
            'fields': {key: field['value'] for key, field in fields.items()},
            'field_quality': {key: {
                'valid': field['valid'],
                'ocr_confidence': field['ocr_confidence'],
                'detection_confidence': field['detection_confidence'],
                'errors': field.get('errors', []),
            } for key, field in fields.items()},
            'warnings': report['warnings'],
        })
        if 'verification' in report:
            result['verification'] = report['verification']
        if full_report:
            result['report'] = report
    except torch.cuda.OutOfMemoryError:
        # Fail the run rather than silently treating GPU exhaustion as bad IDs.
        raise RuntimeError('CUDA out of memory; reduce --workers') from None
    except (OSError, ValueError) as exc:
        # Exception text may contain sensitive paths or OCR data; don't log it.
        error_type = 'PdfPasswordError' if isinstance(exc, PdfPasswordError) else type(exc).__name__
        result.update(status='error', error_type=error_type)
    result['processing_time_sec'] = round(time.perf_counter() - start, 4)
    return result


def write_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         delete=False) as f:
            temp = Path(f.name)
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--weights', type=Path, default=os.environ.get('IDCARD_WEIGHTS'))
    parser.add_argument('--form-file', type=Path, help='JSON form shared by all inputs')
    parser.add_argument('--doc-type', choices=('aadhaar', 'pan', 'dl', 'none'))
    parser.add_argument('--pdf-password-file', type=Path)
    parser.add_argument('--pdf-page', type=int)
    parser.add_argument('--rotate', type=int, choices=(0, 90, 180, 270), default=0)
    parser.add_argument('--no-auto-orient', action='store_true')
    parser.add_argument('--full-report', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.cpu_threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error('workers, cpu-threads and limit must be positive')
    source, dest = args.input.resolve(), args.output.resolve()
    if not (source.is_dir() or source.is_file()):
        parser.error('input must be an existing file or directory')
    if dest.is_relative_to(source) or source.is_relative_to(dest):
        parser.error('input and output paths must not overlap')
    if dest.exists() and dest.is_dir() != source.is_dir():
        parser.error('output must be a file for single input or a directory for batch input')
    if args.pdf_page is not None and args.pdf_page < 1:
        parser.error('pdf-page must be positive')
    weights = args.weights
    if weights is not None and (not weights.is_file() or weights.suffix.lower() != '.pt'):
        parser.error('weights must be an existing .pt checkpoint')
    form = None
    password = None
    try:
        if args.form_file:
            form = json.loads(args.form_file.read_text(encoding='utf-8'))
        if args.pdf_password_file:
            password = args.pdf_password_file.read_text(encoding='utf-8').rstrip('\r\n')
    except (OSError, ValueError):
        parser.error('could not read the form JSON or PDF password file')
    if args.form_file and not isinstance(form, dict):
        parser.error('form JSON must be an object')
    options = (dict(form=form, expected_doc_type=args.doc_type, auto_orient=not args.no_auto_orient,
                    manual_rotation=args.rotate, pdf_password=password, pdf_page=args.pdf_page),
               args.full_report)
    os.umask(0o077)
    if source.is_file():
        jobs = [(source, source.name, dest)]
    else:
        images = sorted(p for p in source.rglob('*') if p.is_file() and not p.is_symlink())
        if args.limit is not None:
            images = images[:args.limit]
        jobs = []
        for path in images:
            relative = path.relative_to(source).as_posix()
            jobs.append((path, relative, dest / (relative + '.json')))
    if not jobs:
        parser.error('input directory has no files')
    counts = {'ok': 0, 'no_card': 0, 'error': 0}
    start = time.perf_counter()
    iterator = iter(jobs)
    # CUDA must be initialized in spawned workers, not forked children.
    workers = min(args.workers, len(jobs))
    model_path = str(weights.resolve()) if weights else None
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=mp.get_context('spawn'),
                             initializer=init_worker,
                             initargs=(args.cpu_threads, model_path, options)) as pool:
        pending = {}
        def submit_next():
            job = next(iterator, None)
            if job is not None:
                image, relative, output = job
                pending[pool.submit(process_one, image, relative)] = output
        for _ in range(min(len(jobs), 2 * workers)):
            submit_next()
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                output = pending.pop(future)
                result = future.result()
                write_atomic(output, result)
                counts[result['status']] += 1
                done = sum(counts.values())
                if done % 25 == 0 or done == len(jobs):
                    print(f'{done}/{len(jobs)} | {done/(time.perf_counter()-start):.2f} files/s | errors={counts["error"]}', file=sys.stderr, flush=True)
                submit_next()
    elapsed = time.perf_counter() - start
    total = sum(counts.values())
    print(json.dumps({'processed': total, **counts,
                      'elapsed_sec': round(elapsed, 2),
                      'files_per_sec': round(total / elapsed, 3),
                      'workers': workers, 'cpu_threads_per_worker': args.cpu_threads}), flush=True)
    return 1 if counts['error'] else 0


if __name__ == '__main__':
    sys.exit(main())
