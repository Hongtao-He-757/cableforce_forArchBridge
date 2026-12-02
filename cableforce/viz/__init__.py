# -*- coding: utf-8 -*-
"""可选的三维显示模块（需要 pyvista / vtk）。

对外只有一件事：把 ``CableStayedArchBridge`` 提取好的模型数据画出来。

    from cableforce.viz.opensees_vis import PyvistaModelDisplay

    points, mesh_data, colors, alpha = bridge._data_for_PyvistaView()
    PyvistaModelDisplay(points, mesh_data, colors, alpha).show()

更常用的入口是 ``bridge.show_bridge()``，它内部做的就是上面两步。

本模块**不依赖 OpenSeesPy**（数据由 bridge 侧准备好），
也不在包导入时被加载——没装 pyvista 不影响建模与求解。
"""
