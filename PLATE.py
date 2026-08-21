import adsk.core, adsk.fusion, traceback

def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = app.activeProduct
        
        if not design:
            ui.messageBox('No active Fusion design. Please open a new design.', 'Error')
            return

        root = design.rootComponent
        tbMgr = adsk.fusion.TemporaryBRepManager.get()
        
        # --- HELPER FUNCTIONS ---
        def create_box(cx, cy, cz, lx, ly, lz):
            center = adsk.core.Point3D.create(cx, cy, cz)
            # X-direction (Length)
            l_dir = adsk.core.Vector3D.create(1, 0, 0)
            # Y-direction (Thickness/Up)
            w_dir = adsk.core.Vector3D.create(0, 1, 0)
            obb = adsk.core.OrientedBoundingBox3D.create(center, l_dir, w_dir, lx, ly, lz)
            return tbMgr.createBox(obb)

        def get_appearance(color_name):
            try:
                design_appr = design.appearances.itemByName(color_name)
                if design_appr: return design_appr
                lib = app.materialLibraries.itemByName('Fusion 360 Appearance Library')
                if lib:
                    lib_appr = lib.appearances.itemByName(color_name)
                    if lib_appr: return design.appearances.addByCopy(lib_appr, color_name)
            except: pass
            return None

        def build_part(comp_name, temp_bodies, color_name):
            occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
            comp = occ.component
            comp.name = comp_name
            baseFeat = comp.features.baseFeatures.add()
            baseFeat.startEdit()
            for body in temp_bodies:
                real_body = comp.bRepBodies.add(body, baseFeat)
                appr = get_appearance(color_name)
                if appr: real_body.appearance = appr
            baseFeat.finishEdit()

        # -------------------------------------------------------------
        # CUSTOM STEPPED BASE PLATE ONLY
        # -------------------------------------------------------------
        # Built using 3 overlapping rectangles that automatically fuse into one solid part.
        
        build_part("Steel_Base_Plate", [
            create_box(17.5, 0.5, 30.0, 35.0, 1.0, 70.0), # 1. Left Section (Motor Area)
            create_box(47.5, 0.5, 45.0, 25.0, 1.0, 40.0), # 2. Middle Section (Transmission Area)
            create_box(80.0, 0.5, 52.5, 40.0, 1.0, 25.0)  # 3. Right Section (Barrel Area)
        ], 'Steel - Satin')

        ui.messageBox('Isolated Stepped Base Plate generated!')

    except:
        if ui:
            ui.messageBox('Failed:\n{}'.format(traceback.format_exc()))