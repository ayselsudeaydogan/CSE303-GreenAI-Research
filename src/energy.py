"""Sample gross battery discharge power from AppleSmartBattery."""
from ctypes import CDLL, POINTER, byref, c_bool, c_char_p, c_int, c_int64, c_uint, c_void_p
from ctypes.util import find_library
from statistics import median
from time import perf_counter


class Battery:
    def __init__(self):
        self.io = CDLL(find_library('IOKit'))
        self.cf = CDLL(find_library('CoreFoundation'))
        self.io.IOServiceMatching.argtypes = [c_char_p]
        self.io.IOServiceMatching.restype = c_void_p
        self.io.IOServiceGetMatchingService.argtypes = [c_uint, c_void_p]
        self.io.IOServiceGetMatchingService.restype = c_uint
        self.io.IORegistryEntryCreateCFProperties.argtypes = [c_uint, POINTER(c_void_p), c_void_p, c_uint]
        self.io.IOObjectRelease.argtypes = [c_uint]
        self.cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_uint]
        self.cf.CFStringCreateWithCString.restype = c_void_p
        self.cf.CFDictionaryGetValue.argtypes = [c_void_p, c_void_p]
        self.cf.CFDictionaryGetValue.restype = c_void_p
        self.cf.CFNumberGetValue.argtypes = [c_void_p, c_int, POINTER(c_int64)]
        self.cf.CFNumberGetValue.restype = c_bool
        self.cf.CFBooleanGetValue.argtypes = [c_void_p]
        self.cf.CFBooleanGetValue.restype = c_bool
        self.cf.CFRelease.argtypes = [c_void_p]
        self.service = self.io.IOServiceGetMatchingService(0, self.io.IOServiceMatching(b'AppleSmartBattery'))
        if not self.service:
            raise OSError('AppleSmartBattery service unavailable')
        names = ('Voltage', 'InstantAmperage', 'ExternalConnected', 'IsCharging', 'CurrentCapacity')
        self.keys = {name: self.cf.CFStringCreateWithCString(None, name.encode(), 0x08000100)
                     for name in names}

    def close(self):
        for key in self.keys.values():
            self.cf.CFRelease(key)
        self.io.IOObjectRelease(self.service)

    def sample(self):
        properties = c_void_p()
        start = perf_counter()
        status = self.io.IORegistryEntryCreateCFProperties(self.service, byref(properties), None, 0)
        stop = perf_counter()
        result = {'t': (start + stop) / 2, 'query_s': stop - start}
        if status or not properties:
            return {**result, 'error': f'IORegistry status {status}'}
        try:
            for name, key in self.keys.items():
                value = self.cf.CFDictionaryGetValue(properties, key)
                if value and name in ('ExternalConnected', 'IsCharging'):
                    result[name] = bool(self.cf.CFBooleanGetValue(value))
                elif value:
                    number = c_int64()
                    if self.cf.CFNumberGetValue(value, 4, byref(number)):
                        result[name] = number.value
        finally:
            self.cf.CFRelease(properties)
        return result


def integrate(samples, start, stop):
    """Integrate only validated discharging windows with bracketing samples."""
    points = [sample for sample in samples if start <= sample['t'] <= stop]
    before = [sample for sample in samples if sample['t'] < start]
    after = [sample for sample in samples if sample['t'] > stop]
    if not before or not after or len(points) < 7 or stop - start < 5:
        return {'estimate_j': None, 'reason': 'insufficient phase duration or samples'}
    points = [before[-1], *points, after[0]]
    watts = []
    for sample in points:
        voltage = sample.get('Voltage', 0)
        current = sample.get('InstantAmperage', 0)
        if (sample.get('ExternalConnected') is not False or sample.get('IsCharging') is not False
                or not 8_000 <= voltage <= 16_000 or not -8_000 <= current < 0):
            return {'estimate_j': None, 'reason': 'battery was not confirmed as the sole discharging supply'}
        watts.append(-current * voltage / 1_000_000)
    times = [sample['t'] for sample in points]
    gaps = [right - left for left, right in zip(times, times[1:])]
    if max(gaps) > max(1, 3 * median(gaps)):
        return {'estimate_j': None, 'reason': 'telemetry sampling gap'}
    if len(set(watts)) < 2:
        return {'estimate_j': None, 'reason': 'power samples did not update'}
    joules = 0.0
    for left, right, first, last in zip(times, times[1:], watts, watts[1:]):
        low, high = max(start, left), min(stop, right)
        slope = (last - first) / (right - left)
        low_w = first + slope * (low - left)
        high_w = first + slope * (high - left)
        joules += (low_w + high_w) * (high - low) / 2
    return {'estimate_j': joules, 'average_w': joules / (stop - start), 'samples': len(points),
            'distinct_power_samples': len(set(watts)), 'max_sample_gap_s': max(gaps)}


# macmon reports deltas of counter readings as average W for the preceding interval.
def integrate_soc(samples, start, stop, interval):
    domains = ('chip_power', 'gpu_power', 'cpu_power', 'ram_power', 'dcs_power')
    energy = dict.fromkeys(domains, 0.0)
    covered = 0.0
    count = 0
    edge_s = 0.0
    for previous, latest in zip(samples, samples[1:]):
        left, right = previous['t'], latest['t']
        overlap = min(stop, right) - max(start, left)
        if overlap <= 0:
            continue
        if right - left > 2.5 * interval or any(
            not isinstance(latest['reading'].get(domain), (int, float))
            or not 0 <= latest['reading'][domain] < 250 for domain in domains
        ):
            continue
        count += 1
        covered += overlap
        if left < start or right > stop:
            edge_s += overlap
        for domain in domains:
            energy[domain] += latest['reading'][domain] * overlap
    duration = stop - start
    cover_ratio = covered / duration
    result = {'coverage_fraction': cover_ratio, 'intervals': count, 'edge_overlap_s': edge_s}
    if count < 4 or cover_ratio < 0.97 or energy['gpu_power'] <= 0 or energy['chip_power'] <= 0:
        return {**result, 'estimate_j': None, 'gpu_j': None,
                'reason': 'insufficient synchronized nonzero SoC/GPU telemetry'}
    return {**result, 'estimate_j': energy['chip_power'], 'average_w': energy['chip_power'] / duration,
            'gpu_j': energy['gpu_power'], 'cpu_estimate_j': energy['cpu_power'],
            'memory_estimate_j': energy['ram_power'] + energy['dcs_power']}
