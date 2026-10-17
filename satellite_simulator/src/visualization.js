/**
 * visualization.js - Interactive 3D Satellite Constellation HUD & Link Highlighting
 *
 * Provides:
 *  - Interactive Node Telemetry HUD on Hover and Click
 *  - Interactive Link Endpoint Highlighting on Link Hover (Highlights both nodes and connecting link)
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
            var K_dynamic = 12;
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
        var highlightNodesTraceIdx = -1;
        for (var k = 0; k < gd.data.length; k++) {
            if (gd.data[k].name === 'Hovered Links') {
                highlightTraceIdx = k;
            } else if (gd.data[k].name === 'Hovered Nodes') {
                highlightNodesTraceIdx = k;
            }
        }

        var selectedTarget = null;
        var lastClickTime = 0;
        var lastClickedKey = null;
        var restylePending = false;

        function extractNodeId(pt) {
            if (!pt) return null;
            if (Array.isArray(pt.customdata) && pt.customdata.length === 1) {
                return String(pt.customdata[0]);
            } else if (typeof pt.customdata === "string") {
                return pt.customdata;
            } else if (pt.text) {
                var rawText = pt.text;
                var m = rawText.match(/(?:Satellite|Ground Station):\s*([\w_-]+)/i) || rawText.match(/<b>([\w_-]+)<\/b>/i) || rawText.match(/^([\w_-]+)/);
                if (m) return m[1];
            }
            return null;
        }

        function extractHoverTarget(pt) {
            if (!pt) return null;
            // 1. Check customdata for link: [u_lbl, v_lbl, hop_idx, path_name]
            if (Array.isArray(pt.customdata) && pt.customdata.length >= 2 && pt.customdata[0] && pt.customdata[1]) {
                return {
                    isLink: true,
                    u: String(pt.customdata[0]),
                    v: String(pt.customdata[1]),
                    hop: pt.customdata[2],
                    pathName: pt.customdata[3] || 'Path Link'
                };
            }
            // 2. Check text fallback for link or direction arrow
            if (pt.text) {
                var rawText = String(pt.text);
                var arrowMatch = rawText.match(/^(?:(.*)\s+Direction:\s+)?Hop\s*(\d+)\s*\(([^)]+)\)\s*(?:→|->|↔)\s*Hop\s*\d+\s*\(([^)]+)\)/);
                if (arrowMatch) {
                    return {
                        isLink: true,
                        u: arrowMatch[3].trim(),
                        v: arrowMatch[4].trim(),
                        hop: arrowMatch[2] ? parseInt(arrowMatch[2], 10) : null,
                        pathName: arrowMatch[1] ? arrowMatch[1].trim() : 'Path Link'
                    };
                }
                var linkMatch = rawText.match(/(?:Hop\s*\d+\s*(?:\(([^)]+)\)|:\s*([^\s→]+)))\s*(?:→|->|↔)\s*(?:Hop\s*\d+\s*(?:\(([^)]+)\)|:\s*([^\s→]+)))/);
                if (linkMatch) {
                    var u = linkMatch[1] || linkMatch[2];
                    var v = linkMatch[3] || linkMatch[4];
                    if (u && v) {
                        return {
                            isLink: true,
                            u: u.trim(),
                            v: v.trim(),
                            hop: null,
                            pathName: 'Path Link'
                        };
                    }
                }
            }
            // 3. Otherwise treat as node
            var nodeId = extractNodeId(pt);
            if (nodeId) {
                return { isLink: false, nodeId: nodeId };
            }
            return null;
        }

        function closeHighlight() {
            selectedTarget = null;
            lastClickedKey = null;
            hud.style.display = "none";
            hud.style.pointerEvents = "none";
            clearHighlights();
        }

        function renderLinkHud(uId, vId, hopIdx, pathName, isClicked) {
            var nodeInfo = getActiveNodeInfo();
            var infoU = nodeInfo[uId] || {};
            var infoV = nodeInfo[vId] || {};

            var typeIconU = (infoU.type === 'Satellite') ? '🛰️' : '📡';
            var typeIconV = (infoV.type === 'Satellite') ? '🛰️' : '📡';
            var planeU = (infoU.plane !== null && infoU.plane !== undefined) ? (" (Plane " + infoU.plane + " #" + infoU.sat_idx + ")") : "";
            var planeV = (infoV.plane !== null && infoV.plane !== undefined) ? (" (Plane " + infoV.plane + " #" + infoV.sat_idx + ")") : "";

            var distStr = "N/A";
            var propStr = "N/A";
            if (infoU.pos && infoV.pos) {
                var dx = infoU.pos[0] - infoV.pos[0];
                var dy = infoU.pos[1] - infoV.pos[1];
                var dz = infoU.pos[2] - infoV.pos[2];
                var distM = Math.sqrt(dx*dx + dy*dy + dz*dz);
                var distKm = distM / 1000.0;
                var propMs = (distM / 299792458.0) * 1000.0;
                distStr = distKm.toLocaleString(undefined, { maximumFractionDigits: 1 }) + " km";
                propStr = propMs.toFixed(2) + " ms";
            }

            var hopTag = (hopIdx !== undefined && hopIdx !== null) ? ("Hop " + hopIdx + " &rarr; " + (Number(hopIdx) + 1)) : "Path Link";
            var pathTag = pathName ? ("<span style='background:rgba(56,189,248,0.2); color:#38bdf8; border:1px solid #38bdf8; border-radius:4px; padding:1px 6px; font-size:10.5px; margin-left:8px;'>" + pathName + "</span>") : "";
            var statusBadge = isClicked ? "<span style='background:rgba(255,0,255,0.25); color:#ff77ff; border:1px solid #ff00ff; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:8px;'>LINK SELECTED</span>" : "";
            var closeBtn = isClicked ? "<button id='hud-close-btn' title='Close highlight' style='position:absolute; top:10px; right:10px; background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.2); border-radius:5px; color:#cbd5e1; font-size:15px; font-weight:bold; line-height:1; width:22px; height:22px; cursor:pointer; display:flex; align-items:center; justify-content:center; transition:all 0.15s ease;' onmouseover='this.style.color=\"#ffffff\";this.style.background=\"rgba(239,68,68,0.5)\";this.style.borderColor=\"#ef4444\";' onmouseout='this.style.color=\"#cbd5e1\";this.style.background=\"rgba(255,255,255,0.08)\";this.style.borderColor=\"rgba(255,255,255,0.2)\";'>&times;</button>" : "";
            var titlePad = isClicked ? "padding-right:26px;" : "";

            hud.style.minWidth = "300px";
            hud.style.maxWidth = "440px";
            hud.style.maxHeight = "";
            hud.style.overflowY = "";
            hud.style.display = "block";
            hud.style.pointerEvents = isClicked ? "auto" : "none";

            hud.innerHTML = closeBtn +
                "<div style='color:#38bdf8; font-weight:bold; font-size:14px; border-bottom:1px solid rgba(255,255,255,0.12); padding-bottom:5px; margin-bottom:6px; " + titlePad + "'>🔗 " + uId + " &rarr; " + vId + statusBadge + "</div>" +
                "<div style='font-size:11.5px; color:#94a3b8; margin-bottom:8px;'><span style='color:#facc15; font-weight:bold;'>" + hopTag + "</span>" + pathTag + "</div>" +
                "<div style='font-size:12px; line-height:1.5; margin-bottom:8px;'>" +
                "  <div><span style='color:#94a3b8;'>Source:</span> " + typeIconU + " <b style='color:#ffd700;'>" + uId + "</b> <span style='color:#94a3b8;'>(" + (infoU.lat_lon || 'N/A') + planeU + ")</span></div>" +
                "  <div><span style='color:#94a3b8;'>Target:</span> " + typeIconV + " <b style='color:#4ade80;'>" + vId + "</b> <span style='color:#94a3b8;'>(" + (infoV.lat_lon || 'N/A') + planeV + ")</span></div>" +
                "</div>" +
                "<div style='font-size:11.5px; border-top:1px solid rgba(255,255,255,0.1); padding-top:6px; display:flex; justify-content:space-between;'>" +
                "  <div><span style='color:#94a3b8;'>Distance:</span> <b style='color:#e2e8f0;'>" + distStr + "</b></div>" +
                "  <div><span style='color:#94a3b8;'>Propagation Delay:</span> <b style='color:#c084fc;'>" + propStr + "</b></div>" +
                "</div>" +
                (isClicked ? "<div style='margin-top:8px; font-size:11px; color:#94a3b8; font-style:italic;'>Press &times; to close highlight view</div>" : "<div style='margin-top:8px; font-size:11px; color:#64748b; font-style:italic;'>Click link to inspect & lock view</div>");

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

        function renderNodeHud(nodeId, isClicked) {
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
                                var isSel = Boolean(pt.is_selected);
                                var isOpt = Boolean(pt.is_oracle || pt.is_optimal);
                                var isLocal = Boolean(pt.is_local_dijkstra || pt.is_reactive);
                                var isLoopTrigger = Boolean(info.is_loop_detector && isSel && (dIdx === decList.length - 1));
                                var rowBg = isLoopTrigger ? "background:rgba(239,68,68,0.28); border-left:3px solid #ff1744;" : 
                                            (isSel ? "background:rgba(56,189,248,0.18); border-left:3px solid #38bdf8;" : 
                                            (isOpt && isLocal ? "background:rgba(250,204,21,0.08); border-left:3px solid #facc15;" :
                                            (isOpt ? "background:rgba(250,204,21,0.08); border-left:3px solid #facc15;" : 
                                            (isLocal ? "background:rgba(255,145,0,0.08); border-left:3px solid #ff9100;" : ""))));

                                var nbrName = pt.neighbor || pt.neighbor_id || "N/A";

                                var isUp = (pt.status === "UP") || (pt.is_active === true);
                                var isDown = (pt.status === "DOWN");
                                var linkTag = isUp ? "<span style='color:#4ade80; font-weight:bold;'>UP</span>" : (isDown ? "<span style='color:#f87171; font-weight:bold;'>DOWN</span>" : "<span style='color:#94a3b8;'>N/A</span>");

                                var rawLogit = (pt.raw_logit !== undefined && pt.raw_logit !== null) ? pt.raw_logit : pt.logit;
                                var logitStr = (typeof rawLogit === 'number') ? (rawLogit >= 0 ? "+" + rawLogit.toFixed(3) : rawLogit.toFixed(3)) : (rawLogit ? String(rawLogit).trim() : '-');

                                var rawProb = (pt.prob !== undefined && pt.prob !== null) ? pt.prob : pt.prob_val;
                                var probStr = (typeof rawProb === 'number') ? (rawProb * 100).toFixed(1) + "%" : (rawProb ? String(rawProb).trim() : '-');

                                var actionStr = pt.action ? String(pt.action).trim() : "";
                                var badge = "";
                                if (isLoopTrigger) {
                                    badge = "<span style='color:#ff1744; font-weight:bold; font-size:10px; background:rgba(239,68,68,0.25); padding:1px 4px; border-radius:3px;'>LOOPED</span>";
                                } else if (isSel) {
                                    badge = "<span style='color:#38bdf8; font-weight:bold;'>&check; CHOSEN</span>";
                                } else if (isOpt && isLocal) {
                                    badge = "<span style='color:#facc15; font-size:10px;'>★ Oracle & Local</span>";
                                } else if (isOpt) {
                                    badge = "<span style='color:#facc15; font-size:10px;'>★ Oracle</span>";
                                } else if (isLocal) {
                                    badge = "<span style='color:#ff9100; font-size:10px;'>⚡ Local</span>";
                                }

                                if (actionStr) {
                                    var actFormatted = actionStr;
                                    if (actionStr.indexOf("[UNUSED PORT]") !== -1) {
                                        actFormatted = "<span style='color:#64748b; font-size:10px;'>" + actionStr + "</span>";
                                    } else if (actionStr.indexOf("MASKED") !== -1) {
                                        actFormatted = "<span style='color:#f87171; font-size:10px;'>" + actionStr + "</span>";
                                    } else if (actionStr.indexOf("TABLE TARGET") !== -1 && !isSel) {
                                        actFormatted = "<span style='color:#60a5fa; font-size:10px;'>" + actionStr + "</span>";
                                    } else {
                                        actFormatted = "<span style='color:#94a3b8; font-size:10px;'>" + actionStr + "</span>";
                                    }
                                    badge = badge ? (badge + " " + actFormatted) : actFormatted;
                                }

                                decHtml += "<tr style='" + rowBg + " border-bottom:1px solid rgba(255,255,255,0.04);'>";
                                decHtml += "<td style='padding:3px 5px; font-weight:bold; color:" + (isSel ? "#38bdf8" : "#e2e8f0") + ";'>Port " + pt.port + "</td>";
                                decHtml += "<td style='padding:3px 5px; color:" + (isSel ? "#facc15" : "#cbd5e1") + ";'>" + nbrName + "</td>";
                                decHtml += "<td style='padding:3px 5px; text-align:center; font-size:10px;'>" + linkTag + "</td>";
                                decHtml += "<td style='padding:3px 5px; text-align:right; font-family:monospace; color:#94a3b8;'>" + logitStr + "</td>";
                                decHtml += "<td style='padding:3px 5px; text-align:right; font-family:monospace; font-weight:bold; color:" + (isSel ? "#38bdf8" : "#e2e8f0") + ";'>" + probStr + "</td>";
                                decHtml += "<td style='padding:3px 5px;'>" + badge + "</td>";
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

        function buildNodeHaloCoords(nodeList) {
            var nx = [], ny = [], nz = [];
            var nodeInfo = getActiveNodeInfo();
            var numPts = 16;

            for (var n = 0; n < nodeList.length; n++) {
                var nId = nodeList[n];
                var info = nodeInfo[nId];
                if (!info || !info.pos) continue;

                var P = info.pos;
                var normP = Math.sqrt(P[0]*P[0] + P[1]*P[1] + P[2]*P[2]);
                if (normP === 0) continue;

                var nVec = [P[0] / normP, P[1] / normP, P[2] / normP];
                var center = [P[0], P[1], P[2]];
                var radius = 68000.0; // 68 km radius to cleanly frame 55 km satellite sphere

                if (info.type === 'Ground Station') {
                    center = [
                        P[0] + 80000.0 * nVec[0],
                        P[1] + 80000.0 * nVec[1],
                        P[2] + 80000.0 * nVec[2]
                    ];
                    radius = 98000.0; // 98 km radius to cleanly frame 80 km ground station sphere
                }

                // Compute two orthonormal tangent vectors u and v perpendicular to nVec
                var ref = (Math.abs(nVec[2]) < 0.9) ? [0, 0, 1] : [0, 1, 0];
                var ux = nVec[1] * ref[2] - nVec[2] * ref[1];
                var uy = nVec[2] * ref[0] - nVec[0] * ref[2];
                var uz = nVec[0] * ref[1] - nVec[1] * ref[0];
                var normU = Math.sqrt(ux*ux + uy*uy + uz*uz);
                ux /= normU; uy /= normU; uz /= normU;

                var vx = nVec[1] * uz - nVec[2] * uy;
                var vy = nVec[2] * ux - nVec[0] * uz;
                var vz = nVec[0] * uy - nVec[1] * ux;

                // Ring 1: Horizontal/tangent ring (in plane of u and v)
                for (var i = 0; i <= numPts; i++) {
                    var theta = (2 * Math.PI * i) / numPts;
                    var c = Math.cos(theta);
                    var s = Math.sin(theta);
                    nx.push(center[0] + radius * (c * ux + s * vx));
                    ny.push(center[1] + radius * (c * uy + s * vy));
                    nz.push(center[2] + radius * (c * uz + s * vz));
                }
                nx.push(null); ny.push(null); nz.push(null);

                // Ring 2: Vertical/meridian ring (in plane of u and nVec)
                for (var i = 0; i <= numPts; i++) {
                    var theta = (2 * Math.PI * i) / numPts;
                    var c = Math.cos(theta);
                    var s = Math.sin(theta);
                    nx.push(center[0] + radius * (c * ux + s * nVec[0]));
                    ny.push(center[1] + radius * (c * uy + s * nVec[1]));
                    nz.push(center[2] + radius * (c * uz + s * nVec[2]));
                }
                nx.push(null); ny.push(null); nz.push(null);
            }

            if (nx.length === 0) {
                return { x: [null], y: [null], z: [null] };
            }
            return { x: nx, y: ny, z: nz };
        }

        function applyNodeSelectionHighlight(nodeId) {
            var hx = [null], hy = [null], hz = [null];
            var nodeAdjacency = getActiveAdjacency();

            if (nodeId && nodeAdjacency[nodeId]) {
                var links = nodeAdjacency[nodeId];
                if (links.length > 0) {
                    hx = []; hy = []; hz = [];
                    for (var i = 0; i < links.length; i++) {
                        var p1 = links[i][0];
                        var p2 = links[i][1];
                        hx.push(p1[0], p2[0], null);
                        hy.push(p1[1], p2[1], null);
                        hz.push(p1[2], p2[2], null);
                    }
                }
            }
            var halo = buildNodeHaloCoords([nodeId]);

            if (!window.Plotly || typeof Plotly.restyle !== "function") return;
            if (highlightTraceIdx < 0 || highlightNodesTraceIdx < 0) return;

            if (restylePending) return;
            restylePending = true;

            requestAnimationFrame(function() {
                restylePending = false;
                try {
                    Plotly.restyle(gd, {
                        x: [hx, halo.x],
                        y: [hy, halo.y],
                        z: [hz, halo.z]
                    }, [highlightTraceIdx, highlightNodesTraceIdx]).catch(function(){});
                } catch(e) {}
            });
        }

        function applyPathLinkSelectionHighlight(uId, vId) {
            var lx = [null], ly = [null], lz = [null];
            var nodeInfo = getActiveNodeInfo();

            if (uId && vId) {
                var infoU = nodeInfo[uId];
                var infoV = nodeInfo[vId];
                if (infoU && infoV && infoU.pos && infoV.pos) {
                    var p1 = infoU.pos;
                    var p2 = infoV.pos;
                    lx = [p1[0], p2[0], null];
                    ly = [p1[1], p2[1], null];
                    lz = [p1[2], p2[2], null];
                }
            }

            var halo = buildNodeHaloCoords([uId, vId]);

            if (!window.Plotly || typeof Plotly.restyle !== "function") return;
            if (highlightTraceIdx < 0 || highlightNodesTraceIdx < 0) return;

            if (restylePending) return;
            restylePending = true;

            requestAnimationFrame(function() {
                restylePending = false;
                try {
                    Plotly.restyle(gd, {
                        x: [lx, halo.x],
                        y: [ly, halo.y],
                        z: [lz, halo.z]
                    }, [highlightTraceIdx, highlightNodesTraceIdx]).catch(function(){});
                } catch(e) {}
            });
        }

        function clearHighlights() {
            if (!window.Plotly || typeof Plotly.restyle !== "function") return;
            if (highlightTraceIdx < 0 || highlightNodesTraceIdx < 0) return;

            requestAnimationFrame(function() {
                try {
                    Plotly.restyle(gd, {
                        x: [[null], [null]],
                        y: [[null], [null]],
                        z: [[null], [null]]
                    }, [highlightTraceIdx, highlightNodesTraceIdx]).catch(function(){});
                } catch(e) {}
            });
        }

        // 1. Hover: When no element is clicked/selected, show floating HUD (no 3D restyle)
        gd.on('plotly_hover', function(data) {
            if (selectedTarget) return; // Keep locked on selected element
            if (!data || !data.points || data.points.length === 0) return;
            var pt = data.points[0];
            if (pt.curveNumber === highlightTraceIdx || pt.curveNumber === highlightNodesTraceIdx) return;

            var target = extractHoverTarget(pt);
            if (!target) return;

            if (target.isLink) {
                renderLinkHud(target.u, target.v, target.hop, target.pathName, false);
            } else if (target.nodeId) {
                var nodeInfo = getActiveNodeInfo();
                if (nodeInfo[target.nodeId]) {
                    renderNodeHud(target.nodeId, false);
                }
            }
        });

        gd.on('plotly_unhover', function(data) {
            if (selectedTarget) return; // Keep locked on selected element
            hud.style.display = "none";
            hud.style.pointerEvents = "none";
        });

        // 2. Click: Highlight & lock selected element (Link or Node)
        gd.on('plotly_click', function(data) {
            if (!data || !data.points || data.points.length === 0) return;
            var pt = data.points[0];
            if (pt.curveNumber === highlightTraceIdx || pt.curveNumber === highlightNodesTraceIdx) return;

            var target = extractHoverTarget(pt);
            if (!target) return;

            var clickKey = target.isLink ? (target.u + "--" + target.v) : target.nodeId;
            var now = Date.now();
            if (clickKey === lastClickedKey && (now - lastClickTime) < 500) {
                return; // Debounce rapid double-click
            }
            lastClickTime = now;
            lastClickedKey = clickKey;

            selectedTarget = target;

            if (target.isLink) {
                renderLinkHud(target.u, target.v, target.hop, target.pathName, true);
                applyPathLinkSelectionHighlight(target.u, target.v);
            } else if (target.nodeId) {
                var nodeInfo = getActiveNodeInfo();
                if (nodeInfo[target.nodeId]) {
                    renderNodeHud(target.nodeId, true);
                    applyNodeSelectionHighlight(target.nodeId);
                }
            }
        });

        // 3. Slider Change: When scrubbing through snapshots, update highlight and HUD for the newly active frame
        gd.on('plotly_sliderchange', function(e) {
            if (selectedTarget) {
                if (selectedTarget.isLink) {
                    renderLinkHud(selectedTarget.u, selectedTarget.v, selectedTarget.hop, selectedTarget.pathName, true);
                    applyPathLinkSelectionHighlight(selectedTarget.u, selectedTarget.v);
                } else if (selectedTarget.nodeId) {
                    renderNodeHud(selectedTarget.nodeId, true);
                    applyNodeSelectionHighlight(selectedTarget.nodeId);
                }
            }
        });
    }

    initClickHighlighting();
});
