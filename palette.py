"""palette.py: the four classic point colours. body cream, back shade, point (darkest), lighter point hairs, nose and lid rims, and the warm brown between cream and point"""
NAMES = ('body', 'back', 'point', 'light', 'nose', 'mid')
KIND = {
    'seal': ('#ecd7c2', '#2d2119', '#171211', '#41332c', '#2b2320', '#6f5948'),
    'chocolate': ('#f6ecdc', '#cdb59c', '#432d22', '#6e5446', '#6a4a43', '#9d806c'),
    'blue': ('#eeeff0', '#b9c0c7', '#434c57', '#74808c', '#454d57', '#89949f'),
    'lilac': ('#f8f2ed', '#dccbc6', '#9a8584', '#c0aca9', '#b98f8c', '#cbb6b2')
}
WALL = '#9aa39a'  # studio wall: a quiet sage grey, so cream, dark brown and blue all stand out against it
lin = lambda h: tuple(((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5))

def paint(D, kind):
    """repaint the whole cat: every material reads its colours from the node group Kind"""
    for i, n in enumerate(NAMES):
        D.node_groups['Kind'].nodes[n].outputs[0].default_value = (*lin(KIND[kind][i]), 1)
