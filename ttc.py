import numpy as np

def ttc_from_widths(old_width, new_width, dt):
    old_u = 1.0/old_width
    new_u = 1.0/new_width
    
    closing_speed = (old_u-new_u)/dt
    
    if closing_speed <= 0:
        return float('inf')
    
    return new_u/closing_speed

history = {}

def update(track_id, t, width):
    if track_id not in history:
        history[track_id] = []
        
    history[track_id].append((t, width))
    
    history[track_id] = [(a,w) for a,w in history[track_id] if t-a <= 1.0]
    
    if len(history[track_id]) < 5:
        return float('inf')
    
    times = [a for a,w in history[track_id]]
    us = [(1/w) for a,w in history[track_id]]
    
    slope, _ = np.polyfit(times, us, 1)
    
    closing_speed = -slope
    
    if closing_speed <= 0:
        return float('inf')
    
    return (1/width)/closing_speed

