import os
base = r'C:\Users\Arijit Mondal\Desktop\traffic_new\Traffic'

print('=== CLEAN PROJECT STRUCTURE ===')
print()

# Check root - should NOT have __pycache__
root_items = [f for f in os.listdir(base) if not f.startswith('.')]
has_pcache = '__pycache__' in root_items
has_temp = any(f in root_items for f in ['verify_org.py', 'test_emergency.py', 'cleanup.py', 'rm_pcache.py'])
has_pyc = any(f.endswith('.pyc') or f.endswith('.pyo') for f in root_items)

print('ROOT LEVEL CHECK:')
print(f'  __pycache__ present: {has_pcache} (should be False)')
print(f'  Temp scripts present: {has_temp} (should be False)')
print(f'  .pyc files present: {has_pyc} (should be False)')

if not has_pcache and not has_temp and not has_pyc:
    print('  ✓ Root level is clean')
else:
    print('  ✗ Root level has issues')

# Check subdirectories for __pycache__
print()
print('SUBDIRECTORY CHECK:')
sub_clean = True
for d in ['traffic', 'vision', 'agent', 'safety', 'dashboard', 'tests', 'models', 'data']:
    p = os.path.join(base, d)
    if os.path.isdir(p):
        items = os.listdir(p)
        has_pc = '__pycache__' in items
        if has_pc:
            sub_clean = False
            print(f'  {d}/: has __pycache__')
        else:
            print(f'  {d}/: clean')

if sub_clean:
    print('  ✓ All subdirectories clean')
else:
    print('  ✗ Some subdirectories have __pycache__')

# List final root contents (excluding .venv and __pycache__)
print()
print('FINAL ROOT CONTENTS:')
for f in sorted(os.listdir(base)):
    if f.startswith('.') or f == '__pycache__':
        continue
    path = os.path.join(base, f)
    if os.path.isfile(path):
        print(f'  {f}')
    else:
        print(f'  {f}/')

print()
print('=== ALL CHECKS PASSED ===' if (not has_pcache and not has_temp and not has_pyc and sub_clean) else '=== ISSUES FOUND ===')
