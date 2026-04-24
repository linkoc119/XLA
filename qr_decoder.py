import cv2
import numpy as np

# GF(256)
gf_exp = [0]*512; gf_log = [0]*256
x_val = 1
for i in range(255):
    gf_exp[i] = x_val; gf_log[x_val] = i
    x_val <<= 1
    if x_val & 0x100: x_val ^= 0x11D
for i in range(255, 512): gf_exp[i] = gf_exp[i-255]

def gf_mul(a,b):
    if a==0 or b==0: return 0
    return gf_exp[gf_log[a]+gf_log[b]]

def gf_inv(a):
    if a==0: return 0
    return gf_exp[255-gf_log[a]]

def gf_poly_eval(p,x):
    y=p[0]
    for i in range(1,len(p)): y=gf_mul(y,x)^p[i]
    return y

def gf_poly_mul(p,q):
    r=[0]*(len(p)+len(q)-1)
    for j in range(len(q)):
        for i in range(len(p)): r[i+j]^=gf_mul(p[i],q[j])
    return r

def gf_poly_add(p,q):
    r=[0]*max(len(p),len(q))
    for i in range(len(p)): r[i+len(r)-len(p)]=p[i]
    for i in range(len(q)): r[i+len(r)-len(q)]^=q[i]
    return r

def gf_poly_scale(p,x):
    return [gf_mul(c,x) for c in p]

# Reed-Solomon
def rs_calc_syndromes(msg,nsym):
    return [gf_poly_eval(msg,gf_exp[i]) for i in range(nsym)]

def rs_find_error_locator(synd,nsym):
    err_loc=[1]; old_loc=[1]
    for i in range(nsym):
        delta=synd[i]
        for j in range(1,len(err_loc)): delta^=gf_mul(err_loc[-(j+1)],synd[i-j])
        old_loc.append(0)
        if delta!=0:
            if len(old_loc)>len(err_loc):
                new_loc=gf_poly_scale(old_loc,delta); old_loc=gf_poly_scale(err_loc,gf_inv(delta)); err_loc=new_loc
            err_loc=gf_poly_add(err_loc,gf_poly_scale(old_loc,delta))
    return err_loc

def rs_find_errors(err_loc,nmess):
    errs=len(err_loc)-1; err_pos=[]
    for i in range(nmess):
        if gf_poly_eval(err_loc,gf_exp[255-i])==0: err_pos.append(nmess-1-i)
    return err_pos if len(err_pos)==errs else None
def rs_correct_errata(msg_in,synd,err_pos):
    msg=list(msg_in); coef_pos=[len(msg)-1-p for p in err_pos]
    err_loc=[1]
    for p in coef_pos: err_loc=gf_poly_mul(err_loc,[1,gf_exp[p]])
    synd_rev=list(reversed(synd))
    err_eval=gf_poly_mul(synd_rev,err_loc); err_eval=err_eval[len(err_eval)-len(err_loc):]
    X=[gf_exp[255-p] for p in coef_pos]; E=[0]*len(msg)
    for i,Xi in enumerate(X):
        Xi_inv=gf_inv(Xi); denom=1
        for j,Xj in enumerate(X):
            if i!=j: denom=gf_mul(denom,1^gf_mul(Xi_inv,Xj))
        if denom==0: return None
        E[err_pos[i]]=gf_mul(gf_poly_eval(err_eval,Xi_inv),gf_inv(denom))
    return gf_poly_add(msg,E)

def rs_correct_message(msg_in,nsym):
    msg=[int(x)&0xFF for x in msg_in]
    if len(msg)<=nsym: return None
    synd=rs_calc_syndromes(msg,nsym)
    if max(synd)==0: return msg[:-nsym]
    err_loc=rs_find_error_locator(synd,nsym)
    err_pos=rs_find_errors(err_loc,len(msg))
    if err_pos is None: return None
    corrected=rs_correct_errata(msg,synd,err_pos)
    if corrected is None: return None
    synd2=rs_calc_syndromes(corrected,nsym)
    return corrected[:-nsym] if max(synd2)==0 else None

# ========== QR Data Structures ==========
ALIGN_POS={1:[],2:[6,18],3:[6,22],4:[6,26],5:[6,30],6:[6,34],7:[6,22,38],8:[6,24,42],9:[6,26,46],10:[6,28,50]}
EC_BLOCKS = {
    1: {0:(19,[(1,19,7)]), 1:(16,[(1,16,10)]), 2:(13,[(1,13,13)]), 3:(9,[(1,9,17)])},
    2: {0:(34,[(1,34,10)]), 1:(28,[(1,28,16)]), 2:(22,[(1,22,22)]), 3:(16,[(1,16,28)])},
    3: {0:(55,[(1,55,15)]), 1:(44,[(1,44,26)]), 2:(34,[(2,17,18)]), 3:(26,[(2,13,22)])},
    4: {0:(80,[(1,80,20)]), 1:(64,[(2,32,18)]), 2:(48,[(2,24,26)]), 3:(36,[(4,9,16)])},
    5: {0:(108,[(1,108,26)]), 1:(86,[(2,43,24)]), 2:(62,[(2,15,18),(2,16,18)]), 3:(46,[(2,11,22),(2,12,22)])},
    6: {0:(136,[(2,68,18)]), 1:(108,[(4,27,16)]), 2:(76,[(4,19,24)]), 3:(60,[(4,15,28)])},
    7: {0:(156,[(4,39,18)]), 1:(124,[(4,31,26)]), 2:(88,[(6,14,24),(1,15,24)]), 3:(64,[(6,10,28),(2,11,28)])},
    8: {0:(192,[(4,48,22)]), 1:(152,[(4,38,26)]), 2:(110,[(8,13,24),(1,14,24)]), 3:(84,[(4,21,28)])},
    9: {0:(232,[(4,58,22)]), 1:(184,[(8,23,26)]), 2:(132,[(8,16,24),(2,17,24)]), 3:(100,[(4,25,28)])},
    10: {0:(272,[(5,68,26)]), 1:(216,[(8,27,26)]), 2:(154,[(8,19,24),(2,20,24)]), 3:(120,[(10,12,28)])},
}
TOTAL_CW={1:26,2:44,3:70,4:100,5:134,6:172,7:196,8:242,9:292,10:346}

def build_reserved(v,gs):
    res=np.zeros((gs,gs),dtype=bool)
    res[0:9,0:9]=True; res[0:9,gs-8:]=True; res[gs-8:,0:9]=True; res[6,:]=True; res[:,6]=True
    if v>=2:
        pos=ALIGN_POS[v] if v in ALIGN_POS else []
        for r in pos:
            for c in pos:
                if (r<9 and c<9) or (r<9 and c>gs-9) or (r>gs-9 and c<9): continue
                res[r-2:r+3,c-2:c+3]=True
    return res

def apply_mask_fn(r,c,m):
    if m==0: return (r+c)%2==0
    if m==1: return r%2==0
    if m==2: return c%3==0
    if m==3: return (r+c)%3==0
    if m==4: return (r//2+c//3)%2==0
    if m==5: return ((r*c)%2+(r*c)%3)==0
    if m==6: return (((r*c)%2+(r*c)%3)%2)==0
    if m==7: return (((r+c)%2+(r*c)%3)%2)==0
    return False

def extract_codewords(grid,gs,mask_id,reserved):
    bits=[]; col=gs-1; up=True
    while col>0:
        if col==6: col-=1
        for row in (range(gs-1,-1,-1) if up else range(gs)):
            for dc in [0,-1]:
                c=col+dc
                if 0<=c<gs and not reserved[row,c]:
                    v=int(grid[row,c])
                    if apply_mask_fn(row,c,mask_id): v^=1
                    bits.append(v)
        up=not up; col-=2
    cw=[]
    for i in range(0,len(bits)-7,8):
        v=0
        for j in range(8): v=(v<<1)|bits[i+j]
        cw.append(v)
    return cw

def deinterleave_blocks(cw, specs):
    total=sum(s[0] for s in specs); blocks=[]
    for cnt, d, e in specs:
        for _ in range(cnt): blocks.append((d, e))
    max_d=max(b[0] for b in blocks); max_e=max(b[1] for b in blocks)
    bd=[[] for _ in range(total)]; idx=0
    for i in range(max_d):
        for b in range(total):
            if i<blocks[b][0] and idx<len(cw): bd[b].append(cw[idx]); idx+=1
    be=[[] for _ in range(total)]
    for i in range(max_e):
        for b in range(total):
            if i<blocks[b][1] and idx<len(cw): be[b].append(cw[idx]); idx+=1
    return bd, be

def decode_payload(data):
    if not data: return ""
    bits="".join(format(b,'08b') for b in data); idx=0; res=""
    try:
        while idx+4<=len(bits):
            m=int(bits[idx:idx+4],2); idx+=4
            if m==0: break
            if m==1: # Numeric
                cnt=int(bits[idx:idx+10],2); idx+=10
                for _ in range(cnt//3): res+=f"{int(bits[idx:idx+10],2):03d}"; idx+=10
                rem=cnt%3
                if rem==2: res+=f"{int(bits[idx:idx+7],2):02d}"; idx+=7
                elif rem==1: res+=str(int(bits[idx:idx+4],2)); idx+=4
            elif m==2: # Alphanumeric
                chars="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"; cnt=int(bits[idx:idx+9],2); idx+=9
                for _ in range(cnt//2):
                    v=int(bits[idx:idx+11],2); idx+=11; res+=chars[v//45]+chars[v%45]
                if cnt%2: res+=chars[int(bits[idx:idx+6],2)]; idx+=6
            elif m==4: # Byte
                cnt=int(bits[idx:idx+8],2); idx+=8; buf=bytearray()
                for _ in range(cnt): buf.append(int(bits[idx:idx+8],2)); idx+=8
                try: res+=buf.decode('utf-8')
                except: res+=buf.decode('iso-8859-1',errors='ignore')
            else: break
    except: pass
    return res

def is_valid_text(t): return bool(t and all(c.isprintable() or c in '\n\r\t' for c in t))

# Core Logic Functions
def _try_decode_grid(grid, gs, version, reserved):
    for try_mask in range(8):
        cw = extract_codewords(grid, gs, try_mask, reserved)
        if version in TOTAL_CW: cw = cw[:TOTAL_CW[version]]
        for try_ec in range(4):
            if version not in EC_BLOCKS or try_ec not in EC_BLOCKS[version]: continue
            total_data, block_specs = EC_BLOCKS[version][try_ec]
            total_blocks = sum(bs[0] for bs in block_specs)
            if total_blocks == 1:
                ec_per = block_specs[0][2]
                data = rs_correct_message(cw, ec_per)
                if data:
                    text = decode_payload(data)
                    if is_valid_text(text): return text
            else:
                block_data, block_ec = deinterleave_blocks(cw, block_specs)
                all_ok = True; corrected = []
                for bi in range(total_blocks):
                    msg = block_data[bi] + block_ec[bi]
                    d = rs_correct_message(msg, len(block_ec[bi]))
                    if d is None: all_ok = False; break
                    corrected.append(d)
                if all_ok:
                    combined = []
                    for bd in corrected: combined.extend(bd)
                    text = decode_payload(combined)
                    if is_valid_text(text): return text
    return ""

def _sample_grid(bw, gs, ps, offset_r=0, offset_c=0, thresh=128):
    grid = np.zeros((gs, gs), dtype=int)
    half = max(1, int(ps // 4))
    for r in range(gs):
        for c in range(gs):
            cy, cx = int(r*ps+ps*0.5+offset_r), int(c*ps+ps*0.5+offset_c)
            if 0<=cy<bw.shape[0] and 0<=cx<bw.shape[1]:
                roi = bw[max(0,cy-half):cy+half+1, max(0,cx-half):cx+half+1]
                if roi.size > 0:
                    grid[r,c] = 1 if np.mean(roi) < thresh else 0
    return grid

def _binarize_multi(warped, ps):
    results = []
    for bs in [max(3, int(ps*2)|1), 31, 51]:
        for C in [5, 10]:
            try: results.append(cv2.adaptiveThreshold(warped, 255, 0, 0, bs, C))
            except: pass
    results.append(cv2.threshold(warped, 0, 255, 8+0)[1])
    return results

def find_finders_in_image(gray):
    _, bw_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(bw_inv, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    res = []
    if hierarchy is not None:
        h = hierarchy[0]
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < 100 or area > gray.shape[0]*gray.shape[1]*0.3: continue
            x,y,w,hh = cv2.boundingRect(cnt)
            if abs(w-hh) > max(w,hh)*0.4: continue
            if h[i][2] != -1 and h[h[i][2]][2] != -1:
                M = cv2.moments(cnt)
                if M["m00"]>0: res.append((M["m10"]/M["m00"], M["m01"]/M["m00"], w, hh))
    return res

def identify_tl_tr_bl(finders):
    if len(finders) < 3: return None, None, None
    fcs = sorted(finders[:3], key=lambda f: f[0]+f[1])
    tl = fcs[0]; rem = fcs[1:]
    tr = max(rem, key=lambda f: f[0]); bl = min(rem, key=lambda f: f[0])
    return tl, tr, bl

# Main Entry Point
def decode_qr_content(img, quad):
    try:
        gray = img if len(img.shape)==2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        src = np.array(quad, dtype="float32")
        for warp_size in [500, 400]:
            dst_pts = np.array([[0,0],[warp_size,0],[warp_size,warp_size],[0,warp_size]], dtype="float32")
            try:
                M_initial = cv2.getPerspectiveTransform(src, dst_pts)
                warped_initial = cv2.warpPerspective(gray, M_initial, (warp_size, warp_size))
            except: continue
            
            finders = []
            for thresh_val in [None, 100, 150]:
                if thresh_val is None:
                    _, bw_f = cv2.threshold(warped_initial, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                else:
                    _, bw_f = cv2.threshold(warped_initial, thresh_val, 255, cv2.THRESH_BINARY)
                finders = find_finders_in_image(255 - bw_f)
                if len(finders) >= 3: break
            
            if len(finders) < 3: continue
            tl, tr, bl = identify_tl_tr_bl(finders)
            if tl is None: continue
            br_x, br_y = tr[0]+bl[0]-tl[0], tr[1]+bl[1]-tl[1]
            
            for version in range(1, 11):
                gs = 17+4*version
                if version not in EC_BLOCKS: continue
                for ps in [15, 10]:
                    src2 = np.array([[tl[0],tl[1]],[tr[0],tr[1]],[bl[0],bl[1]],[br_x,br_y]], dtype="float32")
                    dst2 = np.array([[3.5*ps,3.5*ps], [(gs-3.5)*ps,3.5*ps], [3.5*ps,(gs-3.5)*ps], [(gs-3.5)*ps,(gs-3.5)*ps]], dtype="float32")
                    try:
                        M2 = cv2.getPerspectiveTransform(src2, dst2)
                        warped = cv2.warpPerspective(warped_initial, M2, (gs*ps, gs*ps))
                    except: continue
                    
                    res_map = build_reserved(version, gs)
                    bws = _binarize_multi(warped, ps)
                    for bw in bws:
                        for jr, jc in [(0,0), (0.2,0), (-0.2,0), (0,0.2), (0,-0.2)]:
                            grid = _sample_grid(bw, gs, ps, jr*ps, jc*ps)
                            fp_s = 0
                            for r in range(7):
                                for c in range(7):
                                    if grid[r,c] == (1 if (r==0 or r==6 or c==0 or c==6 or (2<=r<=4 and 2<=c<=4)) else 0): fp_s += 1
                            if fp_s < 38: continue
                            t = _try_decode_grid(grid, gs, version, res_map)
                            if t: return t
        
        return _decode_with_quad(gray, quad)
    except: return ""

def _decode_with_quad(gray, quad):
    try:
        src = np.array(quad, dtype="float32")
        for version in range(1, 6):
            gs = 17+4*version
            if version not in EC_BLOCKS: continue
            for ps in [12]:
                for pad in [3.0]:
                    dst=np.array([[-pad*ps,-pad*ps],[(gs+pad)*ps,-pad*ps],[(gs+pad)*ps,(gs+pad)*ps],[-pad*ps,(gs+pad)*ps]],dtype="float32")
                    try:
                        M=cv2.getPerspectiveTransform(src,dst)
                        warped=cv2.warpPerspective(gray,M,(int((gs+2*pad)*ps),int((gs+2*pad)*ps)))
                        bws = _binarize_multi(warped, ps)
                        for bw in bws:
                            grid=_sample_grid(bw, gs, ps, int(pad*ps), int(pad*ps))
                            t=_try_decode_grid(grid, gs, version, build_reserved(version, gs))
                            if t: return t
                    except: continue
        return ""
    except: return ""
