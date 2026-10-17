/**
 * visualization.js - Interactive 3D Satellite Constellation HUD & Link Highlighting
 *
 * Provides:
 *  - Interactive Node Telemetry HUD on Hover and Click
 *  - Hop-by-Hop Routing Decision Breakdown (logits, probabilities, port choices)
 *  - Radial 3D Link Highlighting (elevated by 35 km)
 *  - Multi-Snapshot Slider State Synchronization
 *  - Routing Loop Detector & Target Warning Banners
 */

document.addEventListener("DOMContentLoaded", function() {
    function initClickHighlighting() {
        var plotDivs = document.getElementsByClassName("plotly-graph-div");
        if (!plotDivs || plotDivs.length === 0) {
            setTimeout(initClickHighlighting, 150);
            return;
        }
        var gd = plotDivs[0];

        function detectCurrentFrameIndex() {
            if (!window.FRAMES_ADJACENCY || window.FRAMES_ADJACENCY.length <= 1) return 0;
            if (gd.layout && gd.layout.sliders && gd.layout.sliders.length > 0 && typeof gd.layout.sliders[0].active === 'number') {
                return gd.layout.sliders[0].active;
            }
            var K_dynamic = 10;
            var num_static = 5;
            for (var j = 0; j < window.FRAMES_ADJACENCY.length; j++) {
                var trIdx = num_static + j * K_dynamic;
                if (trIdx < gd.data.length && gd.data[trIdx].visible === true) {
                    return j;
                }
            }
            return 0;
        }

        function getActiveAdjacency() {
            var idx = detectCurrentFrameIndex();
            if (window.FRAMES_ADJACENCY && window.FRAMES_ADJACENCY[idx]) {
                return window.FRAMES_ADJACENCY[idx];
            }
            return window.NODE_ADJACENCY || {};
        }

        function getActiveNodeInfo() {
            var idx = detectCurrentFrameIndex();
            if (window.FRAMES_INFO && window.FRAMES_INFO[idx]) {
                return window.FRAMES_INFO[idx];
            }
            return window.NODE_INFO || {};
        }

        // Inject HUD Container Panel
        var hud = document.createElement("div");
        hud.id = "hover-node-hud";
        hud.style.cssText = "position: absolute; top: 16px; right: 16px; background: rgba(11, 15, 25, 0.94); backdrop-filter: blur(12px); color: #f8fafc; border: 1px solid rgba(56, 189, 248, 0.6); border-radius: 10px; padding: 12px 18px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 13px; z-index: 9999; pointer-events: none; display: none; box-shadow: 0 8px 32px rgba(0,0,0,0.7); line-height: 1.5; min-width: 240px; scrollbar-width: thin; scrollbar-color: rgba(56,189,248,0.5) rgba(11,15,25,0.5);";
        if (gd.parentNode) gd.parentNode.style.position = "relative";
        (gd.parentNode || document.body).appendChild(hud);

        var highlightTraceIdx = -1;
        for (var k = 0; k < gd.data.length; k++) {
            if (gd.data[k].name === 'Hovered Links') {
                highlightTraceIdx = k;
                break;
            }
        }

        var selectedNodeId = null;
        var lastClickTime = 0;
        var lastClickedNodeId = null;

        function extractNodeId(pt) {
            if (!pt) return null;
            if (Array.isArray(pt.customdata) && pt.customdata.length > 0) {
                return pt.customdata[0];
            } else if (typeof pt.customdata === "string") {
                return pt.customdata;
            } else if (pt.text) {
                var rawText = pt.text;
                var m = rawText.match(/(?:Satellite|Ground Station):\s*([\w_-]+)/i) || rawText.match(/<b>([\w_-]+)<\/b>/i) || rawText.match(/^([\w_-]+)/);
                if (m) return m[1];
            }
            return null;
        }

        function closeHighlight() {
            selectedNodeId = null;
            lastClickedNodeId = null;
            hud.style.display = "none";
            hud.style.pointerEvents = "none";
            applyLinkHighlight(null);
        }

        function renderHud(nodeId, isClicked) {
            var nodeInfo = getActiveNodeInfo();
            var nodeAdjacency = getActiveAdjacency();
            if (!nodeId || !nodeInfo[nodeId]) {
                hud.style.display = "none";
                hud.style.pointerEvents = "none";
                return;
            }
            var info = nodeInfo[nodeId] || {};
            var links = nodeAdjacency[nodeId] || [];
            var typeIcon = (info.type === 'Satellite') ? '🛰️' : '📡';
            var planeStr = (info.plane !== null && info.plane !== undefined) ? (" | Plane " + info.plane + " #" + info.sat_idx) : "";
            var statusBadge = isClicked ? "<span style='background:rgba(255,0,255,0.25); color:#ff77ff; border:1px solid #ff00ff; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:8px;'>SELECTED</span>" : "";
            if (info.is_loop_detector) {
                statusBadge += "<span style='background:rgba(239,68,68,0.25); color:#ff1744; border:1px solid #ef4444; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:6px; font-weight:bold;'>LOOP DETECTED</span>";
            } else if (info.is_loop_target) {
                statusBadge += "<span style='background:rgba(239,68,68,0.25); color:#ff5252; border:1px solid #ef4444; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:6px; font-weight:bold;'>LOOP TARGET</span>";
            }
            var closeBtn = isClicked ? "<button id='hud-close-btn' title='Close highlight' style='position:absolute; top:10px; right:10px; background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.2); border-radius:5px; color:#cbd5e1; font-size:15px; font-weight:bold; line-height:1; width:22px; height:22px; cursor:pointer; display:flex; align-items:center; justify-content:center; transition:all 0.15s ease;' onmouseover='this.style.color=\"#ffffff\";this.style.background=\"rgba(239,68,68,0.5)\";this.style.borderColor=\"#ef4444\";' onmouseout='this.style.color=\"#cbd5e1\";this.style.background=\"rgba(255,255,255,0.08)\";this.style.borderColor=\"rgba(255,255,255,0.2)\";'>&times;</button>" : "";
            var titlePad = isClicked ? "padding-right:26px;" : "";

            var loopBanner = "";
            if (info.loop_info) {
                var l = info.loop_info;
                var priorText = (l.prior_hops && l.prior_hops.length > 0) ? ("prior: " + l.prior_hops.map(function(h){ return "H" + h; }).join(", ")) : "re-visited";
                if (info.is_loop_detector) {
                    loopBanner = "<div style='background:rgba(239,68,68,0.22); border:1.5px solid #ef4444; border-radius:6px; padding:8px 12px; margin-bottom:10px; color:#fee2e2; font-size:12px; line-height:1.45;'>" +
                        "<div style='color:#ff1744; font-weight:bold; font-size:12.5px; margin-bottom:3px;'>⚠️ ROUTING LOOP DETECTED HERE</div>" +
                        "<div>Forwarded packet to <b style='color:#fca5a5;'>" + (l.target_id || ("node_" + l.target_idx)) + "</b> (Hop " + l.hop_count + "), but this node was already visited at <b>" + priorText + "</b>. Forwarding aborted to prevent endless cycling.</div>" +
                        "</div>";
                } else if (info.is_loop_target) {
                    loopBanner = "<div style='background:rgba(239,68,68,0.22); border:1.5px solid #ef4444; border-radius:6px; padding:8px 12px; margin-bottom:10px; color:#fee2e2; font-size:12px; line-height:1.45;'>" +
                        "<div style='color:#ff1744; font-weight:bold; font-size:12.5px; margin-bottom:3px;'>🔄 RE-VISITED NODE (LOOP TARGET)</div>" +
                        "<div>Incoming loop edge from <b style='color:#fca5a5;'>" + (l.detected_at_id || ("node_" + l.detected_at_idx)) + "</b> at Hop " + l.hop_count + ". This node was previously visited at <b>" + priorText + "</b>.</div>" +
                        "</div>";
                }
            }

            var decHtml = "";
            var hasHopDecision = false;
            if (info.hop_decision) {
                var decList = Array.isArray(info.hop_decision) ? info.hop_decision : [info.hop_decision];
                if (decList.length > 0) {
                    hasHopDecision = true;
                    for (var dIdx = 0; dIdx < decList.length; dIdx++) {
                        var dec = decList[dIdx];
                        var tblTargetStr = dec.table_info || "N/A";
                        var optInfoStr = dec.oracle_info || dec.optimal_info;
                        var optChoiceHtml = optInfoStr ? (" | <span style='color:#94a3b8;'>Oracle Choice:</span> <span style='color:#facc15; font-weight:bold;'>" + optInfoStr + "</span>") : "";
                        var reactInfoStr = dec.local_dijkstra_info || dec.reactive_info;
                        var reactChoiceHtml = reactInfoStr ? (" | <span style='color:#94a3b8;'>Local Dijkstra:</span> <span style='color:#ff9100; font-weight:bold;'>" + reactInfoStr + "</span>") : "";
                        var infStr = (typeof dec.hop_inf_us === 'number') ? (dec.hop_inf_us.toFixed(2) + " μs") : (dec.hop_inf_us || "0.00 μs");
                        var hopNumStr = (typeof dec.hop_count === 'number') ? (dec.hop_count < 10 ? "0" + dec.hop_count : "" + dec.hop_count) : ("" + dec.hop_count);

                        decHtml += "<div style='border-top:1px solid rgba(255,255,255,0.12); margin-top:10px; padding-top:8px;'>";
                        decHtml += "<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:5px;'>";
                        decHtml += "<span style='color:#38bdf8; font-weight:bold; font-size:13px;'>⚡ Hop " + hopNumStr + " Forwarding</span>";
                        decHtml += "<span style='color:#c084fc; font-size:10.5px; background:rgba(192,132,252,0.15); border:1px solid rgba(192,132,252,0.3); border-radius:4px; padding:1px 6px;'>Target: " + (dec.dst || "N/A") + "</span>";
                        decHtml += "</div>";

                        decHtml += "<div style='font-size:11.5px; line-height:1.45; margin-bottom:6px;'>";
                        decHtml += "<div><span style='color:#94a3b8;'>Next Hop:</span> <b style='color:#facc15;'>Port " + dec.port_selected + " &rarr; " + (dec.selected_neighbor || "N/A") + "</b> <span style='color:#4ade80; font-size:10.5px;'>[" + (dec.selection_type || "") + "]</span></div>";
                        decHtml += "<div><span style='color:#94a3b8;'>Mode:</span> <span style='color:#38bdf8;'>" + (dec.mode || "N/A") + "</span> | <span style='color:#94a3b8;'>Table Route:</span> <span style='color:#60a5fa;'>" + tblTargetStr + "</span>" + optChoiceHtml + reactChoiceHtml + "</div>";
                        decHtml += "<div><span style='color:#94a3b8;'>Inference Latency:</span> <span style='color:#c084fc;'>" + infStr + "</span>" + (typeof dec.avg_inf_us === 'number' ? (" <span style='color:#94a3b8;'>(Route Avg: <b style='color:#c084fc;'>" + dec.avg_inf_us.toFixed(2) + " μs</b>)</span>") : "") + "</div>";
                        decHtml += "</div>";

                        if (dec.ports && dec.ports.length > 0) {
                            decHtml += "<table style='width:100%; border-collapse:collapse; font-size:11px; text-align:left; background:rgba(0,0,0,0.35); border-radius:6px; overflow:hidden;'>";
                            decHtml += "<thead><tr style='background:rgba(255,255,255,0.06); color:#94a3b8; border-bottom:1px solid rgba(255,255,255,0.12);'>";
                            decHtml += "<th style='padding:3px 5px; font-weight:600;'>Port</th>";
                            decHtml += "<th style='padding:3px 5px; font-weight:600;'>Neighbor</th>";
                            decHtml += "<th style='padding:3px 5px; font-weight:600; text-align:center;'>Link</th>";
                            decHtml += "<th style='padding:3px 5px; font-weight:600; text-align:right;'>Logit</th>";
                            decHtml += "<th style='padding:3px 5px; font-weight:600; text-align:right;'>Prob</th>";
                            decHtml += "<th style='padding:3px 5px; font-weight:600;'>Action Status</th>";
                            decHtml += "</tr></thead><tbody>";

                            for (var pI = 0; pI < dec.ports.length; pI++) {
                                var pt = dec.ports[pI];
                                var isSel = pt.is_selected;
                                var isOpt = Boolean(pt.is_oracle || pt.is_optimal);
                                var isLocal = Boolean(pt.is_local_dijkstra || pt.is_reactive);
                                var isLoopTrigger = Boolean(info.is_loop_detector && isSel && (dIdx === decList.length - 1));
                                var rowBg = isLoopTrigger ? "background:rgba(239,68,68,0.28); border-left:3px solid #ff1744;" : 
                                            (isSel ? "background:rgba(56,189,248,0.18); border-left:3px solid #38bdf8;" : 
                                            (isOpt && isLocal ? "background:rgba(250,204,21,0.08); border-left:3px solid #facc15;" :
                                            (isOpt ? "background:rgba(250,204,21,0.08); border-left:3px solid #facc15;" : 
                                            (isLocal ? "background:rgba(255,145,0,0.08); border-left:3px solid #ff9100;" : 
                                            "border-bottom:1px solid rgba(255,255,255,0.03);"))));
                                var linkColor = (pt.status === 'UP') ? "#4ade80" : ((pt.status === 'DOWN') ? "#f87171" : "#64748b");
                                var linkText = (pt.status === 'UP') ? "UP" : ((pt.status === 'DOWN') ? "DOWN" : "-");
                                var nbrColor = isLoopTrigger ? "#fca5a5; font-weight:bold" : 
                                              (isSel ? "#38bdf8; font-weight:bold" : 
                                              (isOpt ? "#facc15; font-weight:bold" : 
                                              (isLocal ? "#ff9100; font-weight:bold" : "#cbd5e1")));
                                var actColor = isLoopTrigger ? "#ff1744; font-weight:bold" : 
                                              (isSel ? "#38bdf8; font-weight:bold" : 
                                              (isOpt ? "#facc15; font-weight:bold" : 
                                              (isLocal ? "#ff9100; font-weight:bold" : 
                                              (pt.is_table ? "#60a5fa" : ((pt.status === 'DOWN') ? "#f87171" : "#94a3b8")))));
                                var actText = pt.action;
                                if (actText.indexOf("[ORACLE CHOICE]") !== -1) {
                                    actText = actText.replace("[ORACLE CHOICE]", "<span style='color:#facc15; font-weight:bold;'>[ORACLE CHOICE]</span>");
                                }
                                if (actText.indexOf("[OPTIMAL CHOICE]") !== -1) {
                                    actText = actText.replace("[OPTIMAL CHOICE]", "<span style='color:#facc15; font-weight:bold;'>[ORACLE CHOICE]</span>");
                                }
                                if (actText.indexOf("[LOCAL DIJKSTRA CHOICE]") !== -1) {
                                    actText = actText.replace("[LOCAL DIJKSTRA CHOICE]", "<span style='color:#ff9100; font-weight:bold;'>[LOCAL DIJKSTRA CHOICE]</span>");
                                }
                                if (actText.indexOf("[REACTIVE CHOICE]") !== -1) {
                                    actText = actText.replace("[REACTIVE CHOICE]", "<span style='color:#ff9100; font-weight:bold;'>[LOCAL DIJKSTRA CHOICE]</span>");
                                }
                                if (actText.indexOf("[TABLE TARGET]") !== -1) {
                                    actText = actText.replace("[TABLE TARGET]", "<span style='color:#60a5fa; font-weight:bold;'>[TABLE TARGET]</span>");
                                }
                                if (isLoopTrigger) {
                                    actText += " <span style='background:#ef4444; color:#ffffff; border-radius:3px; padding:1px 4px; font-size:9.5px; font-weight:bold; margin-left:3px;'>LOOP TRIGGER</span>";
                                }

                                decHtml += "<tr style='" + rowBg + "'>";
                                decHtml += "<td style='padding:2px 5px; color:#e2e8f0; font-family:monospace;'>Port " + pt.port + "</td>";
                                decHtml += "<td style='padding:2px 5px; color:" + nbrColor + ";'>" + pt.neighbor + "</td>";
                                decHtml += "<td style='padding:2px 5px; text-align:center; color:" + linkColor + "; font-weight:bold; font-size:10px;'>" + linkText + "</td>";
                                decHtml += "<td style='padding:2px 5px; text-align:right; color:#94a3b8; font-family:monospace;'>" + pt.raw_logit + "</td>";
                                decHtml += "<td style='padding:2px 5px; text-align:right; color:" + (isSel ? "#4ade80; font-weight:bold" : "#e2e8f0") + "; font-family:monospace;'>" + pt.prob + "</td>";
                                decHtml += "<td style='padding:2px 5px; color:" + actColor + "; font-size:10px;'>" + actText + "</td>";
                                decHtml += "</tr>";
                            }
                            decHtml += "</tbody></table>";
                        }
                        decHtml += "</div>";
                    }
                }
            }

            if (hasHopDecision || info.loop_info) {
                hud.style.minWidth = "420px";
                hud.style.maxWidth = "540px";
                hud.style.maxHeight = "85vh";
                hud.style.overflowY = "auto";
            } else {
                hud.style.minWidth = "240px";
                hud.style.maxWidth = "320px";
                hud.style.maxHeight = "";
                hud.style.overflowY = "";
            }

            hud.style.display = "block";
            hud.style.pointerEvents = isClicked ? "auto" : "none";
            hud.innerHTML = closeBtn +
                            "<div style='color:#38bdf8; font-weight:bold; font-size:14px; border-bottom:1px solid rgba(255,255,255,0.12); padding-bottom:5px; margin-bottom:6px; " + titlePad + "'>" + typeIcon + " " + nodeId + statusBadge + "</div>" +
                            loopBanner +
                            "<div><span style='color:#94a3b8;'>Type:</span> <span style='color:#facc15; font-weight:bold;'>" + (info.type || 'Node') + planeStr + "</span></div>" +
                            "<div><span style='color:#94a3b8;'>Position:</span> <span style='color:#e2e8f0;'>" + (info.lat_lon || 'N/A') + "</span></div>" +
                            "<div><span style='color:#94a3b8;'>Connected Links:</span> <span style='color:#4ade80; font-weight:bold;'>" + links.length + " links</span></div>" +
                            decHtml +
                            (isClicked ? "<div style='margin-top:8px; font-size:11px; color:#94a3b8; font-style:italic;'>Press &times; to close highlight view</div>" : "<div style='margin-top:8px; font-size:11px; color:#64748b; font-style:italic;'>Click node to inspect & lock view</div>");

            if (isClicked) {
                var btn = document.getElementById("hud-close-btn");
                if (btn) {
                    btn.onmousedown = function(e) { if (e) e.stopPropagation(); };
                    btn.onclick = function(e) {
                        if (e) {
                            e.stopPropagation();
                            e.preventDefault();
                        }
                        closeHighlight();
                    };
                }
            }
        }

        function elevateCoords(p, offsetMeters) {
            if (!p || p.length < 3) return p;
            var r = Math.sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
            if (r === 0) return p;
            var s = (r + offsetMeters) / r;
            return [p[0] * s, p[1] * s, p[2] * s];
        }

        function applyLinkHighlight(nodeId) {
            var hx = [null], hy = [null], hz = [null];
            var nodeAdjacency = getActiveAdjacency();
            if (nodeId && nodeAdjacency[nodeId]) {
                var links = nodeAdjacency[nodeId];
                if (links.length > 0) {
                    hx = []; hy = []; hz = [];
                    var radialOffset = 35000.0; // 35 km outward radial elevation to cleanly overlay active routes and 3D arrowheads
                    for (var i = 0; i < links.length; i++) {
                        var p1 = elevateCoords(links[i][0], radialOffset);
                        var p2 = elevateCoords(links[i][1], radialOffset);
                        hx.push(p1[0], p2[0], null);
                        hy.push(p1[1], p2[1], null);
                        hz.push(p1[2], p2[2], null);
                    }
                }
            }
            if (highlightTraceIdx >= 0 && highlightTraceIdx < gd.data.length) {
                gd.data[highlightTraceIdx].x = hx;
                gd.data[highlightTraceIdx].y = hy;
                gd.data[highlightTraceIdx].z = hz;

                if (window.Plotly && typeof Plotly.restyle === "function") {
                    Plotly.restyle(gd, { x: [hx], y: [hy], z: [hz] }, [highlightTraceIdx]).catch(function(){});
                } else if (window.Plotly && typeof Plotly.react === "function") {
                    Plotly.react(gd, gd.data, gd.layout).catch(function(){});
                }
            }
        }

        // 1. Hover: Show HUD info when no node is selected; if a node is selected, keep selection locked
        gd.on('plotly_hover', function(data) {
            if (selectedNodeId) return; // Keep locked on selected node
            if (!data || !data.points || data.points.length === 0) return;
            var nodeId = extractNodeId(data.points[0]);
            var nodeInfo = getActiveNodeInfo();
            if (nodeId && nodeInfo[nodeId]) {
                renderHud(nodeId, false);
            }
        });

        gd.on('plotly_unhover', function(data) {
            if (selectedNodeId) return; // Keep locked on selected node
            hud.style.display = "none";
            hud.style.pointerEvents = "none";
        });

        // 2. Click: Set selection on click (only closed by pressing the 'x' button in the HUD)
        gd.on('plotly_click', function(data) {
            if (!data || !data.points || data.points.length === 0) return;
            var clickedNodeId = extractNodeId(data.points[0]);
            var nodeInfo = getActiveNodeInfo();
            if (!clickedNodeId || !nodeInfo[clickedNodeId]) return;

            var now = Date.now();
            if (clickedNodeId === lastClickedNodeId && (now - lastClickTime) < 500) {
                return; // Ignore rapid double-fire from mouseup event
            }
            lastClickTime = now;
            lastClickedNodeId = clickedNodeId;

            // Always select the clicked node (do not toggle off by clicking again)
            selectedNodeId = clickedNodeId;

            renderHud(selectedNodeId, true);

            setTimeout(function() {
                applyLinkHighlight(selectedNodeId);
            }, 0);
        });

        // 3. Slider Change: When scrubbing through snapshots, update highlight and HUD for the newly active frame
        gd.on('plotly_sliderchange', function(e) {
            if (selectedNodeId) {
                renderHud(selectedNodeId, true);
                applyLinkHighlight(selectedNodeId);
            }
        });

        // Clear initial bounding box placeholder line on startup
        setTimeout(function() {
            if (highlightTraceIdx >= 0 && highlightTraceIdx < gd.data.length && !selectedNodeId) {
                applyLinkHighlight(null);
            }
        }, 100);
    }

    initClickHighlighting();
});
