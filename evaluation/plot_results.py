import tikzplotlib
import matplotlib
import matplotlib.pyplot as plt
import os
import torch
import pickle
import json
import math
from extract_results import extract_results
import pandas as pd


def get_plot_draw_styles():
    plot_draw_style = [{'color': (1.0, 0.0, 0.0), 'line_style': '-'},
                       {'color': (0.0, 1.0, 0.0), 'line_style': '-'},
                       {'color': (0.0, 0.0, 1.0), 'line_style': '-'},
                       {'color': (0.0, 0.0, 0.0), 'line_style': '-'},
                       {'color': (1.0, 0.0, 1.0), 'line_style': '-'},
                       {'color': (0.0, 1.0, 1.0), 'line_style': '-'},
                       {'color': (0.5, 0.5, 0.5), 'line_style': '-'},
                       {'color': (136.0 / 255.0, 0.0, 21.0 / 255.0), 'line_style': '-'},
                       {'color': (1.0, 127.0 / 255.0, 39.0 / 255.0), 'line_style': '-'},
                       {'color': (0.0, 162.0 / 255.0, 232.0 / 255.0), 'line_style': '-'},
                       {'color': (0.0, 0.5, 0.0), 'line_style': '-'},
                       {'color': (1.0, 0.5, 0.2), 'line_style': '-'},
                       {'color': (0.1, 0.4, 0.0), 'line_style': '-'},
                       {'color': (0.6, 0.3, 0.9), 'line_style': '-'},
                       {'color': (0.4, 0.7, 0.1), 'line_style': '-'},
                       {'color': (0.2, 0.1, 0.7), 'line_style': '-'},
                       {'color': (0.7, 0.6, 0.2), 'line_style': '-'},
                       {'color': (255.0 / 255.0, 102.0 / 255.0, 102.0 / 255.0), 'line_style': '-'},
                       {'color': (153.0 / 255.0, 255.0 / 255.0, 153.0 / 255.0), 'line_style': '-'},
                       {'color': (102.0 / 255.0, 102.0 / 255.0, 255.0 / 255.0), 'line_style': '-'},
                       {'color': (255.0 / 255.0, 192.0 / 255.0, 203.0 / 255.0), 'line_style': '-'},
                       # more styles
                       {'color': (1.0, 0.0, 0.0), 'line_style': '--'},
                       {'color': (0.0, 1.0, 0.0), 'line_style': '--'},
                       {'color': (0.0, 0.0, 1.0), 'line_style': '--'},
                       {'color': (0.0, 0.0, 0.0), 'line_style': '--'},
                       {'color': (1.0, 0.0, 1.0), 'line_style': '--'},
                       {'color': (0.0, 1.0, 1.0), 'line_style': '--'},
                       {'color': (0.5, 0.5, 0.5), 'line_style': '--'},
                       {'color': (136.0 / 255.0, 0.0, 21.0 / 255.0), 'line_style': '--'},
                       {'color': (1.0, 127.0 / 255.0, 39.0 / 255.0), 'line_style': '--'},
                       {'color': (0.0, 162.0 / 255.0, 232.0 / 255.0), 'line_style': '--'},
                       {'color': (0.0, 0.5, 0.0), 'line_style': '--'},
                       {'color': (1.0, 0.5, 0.2), 'line_style': '--'},
                       {'color': (0.1, 0.4, 0.0), 'line_style': '--'},
                       {'color': (0.6, 0.3, 0.9), 'line_style': '--'},
                       {'color': (0.4, 0.7, 0.1), 'line_style': '--'},
                       {'color': (0.2, 0.1, 0.7), 'line_style': '--'},
                       {'color': (0.7, 0.6, 0.2), 'line_style': '--'},
                       {'color': (255.0 / 255.0, 102.0 / 255.0, 102.0 / 255.0), 'line_style': '--'},
                       {'color': (153.0 / 255.0, 255.0 / 255.0, 153.0 / 255.0), 'line_style': '--'},
                       {'color': (102.0 / 255.0, 102.0 / 255.0, 255.0 / 255.0), 'line_style': '--'},
                       {'color': (255.0 / 255.0, 192.0 / 255.0, 203.0 / 255.0), 'line_style': '--'},
                       
                       {'color': (1.0, 0.0, 0.0), 'line_style': '-.'},
                       {'color': (0.0, 1.0, 0.0), 'line_style': '-.'},
                       {'color': (0.0, 0.0, 1.0), 'line_style': '-.'},
                       {'color': (0.0, 0.0, 0.0), 'line_style': '-.'},
                       {'color': (1.0, 0.0, 1.0), 'line_style': '-.'},
                       {'color': (0.0, 1.0, 1.0), 'line_style': '-.'},
                       {'color': (0.5, 0.5, 0.5), 'line_style': '-.'},
                       {'color': (136.0 / 255.0, 0.0, 21.0 / 255.0), 'line_style': '-.'},
                       {'color': (1.0, 127.0 / 255.0, 39.0 / 255.0), 'line_style': '-.'},
                       {'color': (0.0, 162.0 / 255.0, 232.0 / 255.0), 'line_style': '-.'},
                       {'color': (0.0, 0.5, 0.0), 'line_style': '-.'},
                       {'color': (1.0, 0.5, 0.2), 'line_style': '-.'},
                       {'color': (0.1, 0.4, 0.0), 'line_style': '-.'},
                       {'color': (0.6, 0.3, 0.9), 'line_style': '-.'},
                       {'color': (0.4, 0.7, 0.1), 'line_style': '-.'},
                       {'color': (0.2, 0.1, 0.7), 'line_style': '-.'},
                       {'color': (0.7, 0.6, 0.2), 'line_style': '-.'},
                       {'color': (255.0 / 255.0, 102.0 / 255.0, 102.0 / 255.0), 'line_style': '-.'},
                       {'color': (153.0 / 255.0, 255.0 / 255.0, 153.0 / 255.0), 'line_style': '-.'},
                       {'color': (102.0 / 255.0, 102.0 / 255.0, 255.0 / 255.0), 'line_style': '-.'},
                       {'color': (255.0 / 255.0, 192.0 / 255.0, 203.0 / 255.0), 'line_style': '-.'},
                       ]

    return plot_draw_style


def check_eval_data_is_valid(eval_data, trackers, dataset):
    """ Checks if the pre-computed results are valid"""
    seq_names = [s.name for s in dataset]
    seq_names_saved = eval_data['sequences']

    tracker_names_f = [(t.tracker_name, t.config_name, t.run_id) for t in trackers]
    tracker_names_f_saved = [(t['name'], t['param'], t['run_id']) for t in eval_data['trackers']]

    return seq_names == seq_names_saved and tracker_names_f == tracker_names_f_saved


def merge_multiple_runs(eval_data):
    new_tracker_names = []
    ave_success_rate_plot_overlap_merged = []
    ave_success_rate_plot_center_merged = []
    ave_success_rate_plot_center_norm_merged = []
    avg_overlap_all_merged = []
    fps_all_merged = []
    time_per_frame_all_merged = []
    x_event_num_per_segment_all_merged = []
    x_event_time_per_segment_all_merged = []
    x_event_rate_all_merged = []
    encoder_time_per_segment_all_merged = []
    decoder_time_per_segment_all_merged = []

    ave_success_rate_plot_overlap = torch.tensor(eval_data['ave_success_rate_plot_overlap'])
    ave_success_rate_plot_center = torch.tensor(eval_data['ave_success_rate_plot_center'])
    ave_success_rate_plot_center_norm = torch.tensor(eval_data['ave_success_rate_plot_center_norm'])
    avg_overlap_all = torch.tensor(eval_data['avg_overlap_all'])
    fps_all = torch.tensor(eval_data['fps_all'])
    time_per_frame_all = torch.tensor(eval_data['time_per_frame_all'])
    x_event_num_per_segment_all = torch.tensor(eval_data['x_event_num_per_segment_all'])
    x_event_time_per_segment_all = torch.tensor(eval_data['x_event_time_per_segment_all'])
    x_event_rate_all = torch.tensor(eval_data['x_event_rate_all'])
    encoder_time_per_segment_all = torch.tensor(eval_data['encoder_time_per_segment_all'])
    decoder_time_per_segment_all = torch.tensor(eval_data['decoder_time_per_segment_all'])

    trackers = eval_data['trackers']
    merged = torch.zeros(len(trackers), dtype=torch.uint8)
    for i in range(len(trackers)):
        if merged[i]:
            continue
        base_tracker = trackers[i]
        new_tracker_names.append(base_tracker)

        match = [t['name'] == base_tracker['name'] for t in trackers]
        match = torch.tensor(match)

        ave_success_rate_plot_overlap_merged.append(ave_success_rate_plot_overlap[:, match, :].mean(1))
        ave_success_rate_plot_center_merged.append(ave_success_rate_plot_center[:, match, :].mean(1))
        ave_success_rate_plot_center_norm_merged.append(ave_success_rate_plot_center_norm[:, match, :].mean(1))
        avg_overlap_all_merged.append(avg_overlap_all[:, match].mean(1))
        fps_all_merged.append(fps_all[:, match].mean(1))
        time_per_frame_all_merged.append(time_per_frame_all[:, match].mean(1))
        x_event_num_per_segment_all_merged.append(x_event_num_per_segment_all[:, match].mean(1))
        x_event_time_per_segment_all_merged.append(x_event_time_per_segment_all[:, match].mean(1))
        x_event_rate_all_merged.append(x_event_rate_all[:, match].mean(1))
        encoder_time_per_segment_all_merged.append(encoder_time_per_segment_all[:, match].mean(1))
        decoder_time_per_segment_all_merged.append(decoder_time_per_segment_all[:, match].mean(1))

        merged[match] = 1

    ave_success_rate_plot_overlap_merged = torch.stack(ave_success_rate_plot_overlap_merged, dim=1)
    ave_success_rate_plot_center_merged = torch.stack(ave_success_rate_plot_center_merged, dim=1)
    ave_success_rate_plot_center_norm_merged = torch.stack(ave_success_rate_plot_center_norm_merged, dim=1)
    avg_overlap_all_merged = torch.stack(avg_overlap_all_merged, dim=1)
    fps_all_merged = torch.stack(fps_all_merged, dim=1)
    time_per_frame_all_merged = torch.stack(time_per_frame_all_merged, dim=1)
    x_event_num_per_segment_all_merged = torch.stack(x_event_num_per_segment_all_merged, dim=1)
    x_event_time_per_segment_all_merged = torch.stack(x_event_time_per_segment_all_merged, dim=1)
    x_event_rate_all_merged = torch.stack(x_event_rate_all_merged, dim=1)
    encoder_time_per_segment_all_merged = torch.stack(encoder_time_per_segment_all_merged, dim=1)
    decoder_time_per_segment_all_merged = torch.stack(decoder_time_per_segment_all_merged, dim=1)

    eval_data['trackers'] = new_tracker_names
    eval_data['ave_success_rate_plot_overlap'] = ave_success_rate_plot_overlap_merged.tolist()
    eval_data['ave_success_rate_plot_center'] = ave_success_rate_plot_center_merged.tolist()
    eval_data['ave_success_rate_plot_center_norm'] = ave_success_rate_plot_center_norm_merged.tolist()
    eval_data['avg_overlap_all'] = avg_overlap_all_merged.tolist()
    eval_data['fps_all'] = fps_all_merged.tolist()
    eval_data['time_per_frame_all'] = time_per_frame_all_merged.tolist()
    eval_data['x_event_num_per_segment_all'] = x_event_num_per_segment_all_merged.tolist()
    eval_data['x_event_time_per_segment_all'] = x_event_time_per_segment_all_merged.tolist()
    eval_data['x_event_rate_all'] = x_event_rate_all_merged.tolist()
    eval_data['encoder_time_per_segment_all'] = encoder_time_per_segment_all_merged.tolist()
    eval_data['decoder_time_per_segment_all'] = decoder_time_per_segment_all_merged.tolist()

    return eval_data


def get_tracker_display_name(tracker):
    if tracker['disp_name'] is None:
        if tracker['run_id'] is None:
            disp_name = '{}_{}'.format(tracker['name'], tracker['param'])
        else:
            disp_name = '{}_{}_{:03d}'.format(tracker['name'], tracker['param'],
                                              tracker['run_id'])
    else:
        disp_name = tracker['disp_name']

    return  disp_name


def plot_draw_save(y, x, scores, trackers, plot_draw_styles, result_plot_path, plot_opts, fig=None, ax=None):
    # Plot settings
    font_size = plot_opts.get('font_size', 12)
    font_size_axis = plot_opts.get('font_size_axis', 13)
    line_width = plot_opts.get('line_width', 2)
    font_size_legend = plot_opts.get('font_size_legend', 13)

    plot_type = plot_opts['plot_type']
    legend_loc = plot_opts['legend_loc']

    xlabel = plot_opts['xlabel']
    ylabel = plot_opts['ylabel']
    xlim = plot_opts['xlim']
    ylim = plot_opts['ylim']

    title = plot_opts['title']

    # Set matplotlib parameters using global rcParams
    matplotlib.rcParams.update({'font.size': font_size})
    matplotlib.rcParams.update({'axes.titlesize': font_size_axis})
    matplotlib.rcParams.update({'axes.titleweight': 'black'})
    matplotlib.rcParams.update({'axes.labelsize': font_size_axis})
    matplotlib.rcParams.update({'font.family': 'Times New Roman'})

    # Check if fig/ax were provided (subplot mode) or need to be created (standalone mode)
    is_subplot_mode = fig is not None and ax is not None
    
    # Use provided fig/ax if available, otherwise create new ones
    if not is_subplot_mode:
        fig, ax = plt.subplots()

    index_sort = scores.argsort(descending=False)

    plotted_lines = []
    legend_text = []

    for id, id_sort in enumerate(index_sort):
        line = ax.plot(x.tolist(), y[id_sort, :].tolist(),
                       linewidth=line_width,
                       color=plot_draw_styles[index_sort.numel() - id - 1]['color'],
                       linestyle=plot_draw_styles[index_sort.numel() - id - 1]['line_style'])

        plotted_lines.append(line[0])

        tracker = trackers[id_sort]
        disp_name = get_tracker_display_name(tracker)

        legend_text.append('{} [{:.1f}]'.format(disp_name, scores[id_sort]))

    ax.legend(plotted_lines[::-1], legend_text[::-1], loc=legend_loc, fancybox=False, edgecolor='black',
              fontsize=font_size_legend, framealpha=1.0)

    ax.set(xlabel=xlabel,
           ylabel=ylabel,
           xlim=xlim, ylim=ylim,
           title=title)

    ax.grid(True, linestyle='-.')
    
    # Only save and apply tight_layout if this is a standalone figure (not subplot mode)
    if not is_subplot_mode:
        fig.tight_layout()
        if result_plot_path is not None:
            tikzplotlib.save('{}/{}_plot.tex'.format(result_plot_path, plot_type))
            fig.savefig('{}/{}_plot.pdf'.format(result_plot_path, plot_type), dpi=300, format='pdf', transparent=True)
        plt.draw()


def check_and_load_precomputed_results(trackers, dataset, report_name, force_evaluation=False, **kwargs):
    # Load data
    eval_data = extract_results(trackers, dataset, report_name, **kwargs)

    # if not check_eval_data_is_valid(eval_data, trackers, dataset):
    #     # print('Pre-computed evaluation data invalid. Re-computing results!')
    #     eval_data = extract_results(trackers, dataset, report_name, **kwargs)
    # else:
    #     # Update display names
    #     tracker_names = [{'name': t.tracker_name, 'param': t.config_name, 'run_id': t.run_id, 'disp_name': t.display_name}
    #                      for t in trackers]
    #     eval_data['trackers'] = tracker_names

    return eval_data


def get_auc_curve(ave_success_rate_plot_overlap, valid_sequence, ignore_failure_seqs=False):
    ave_success_rate_plot_overlap = ave_success_rate_plot_overlap[valid_sequence, :, :]
    if ignore_failure_seqs:
        mask = ave_success_rate_plot_overlap.sum(-1) > 0
        mask = mask.unsqueeze(-1)
        ave_success_rate_plot_overlap = ave_success_rate_plot_overlap * mask.float()
        auc_curve = ave_success_rate_plot_overlap.sum(0) / mask.sum(0) * 100.0
    else:
        auc_curve = ave_success_rate_plot_overlap.mean(0) * 100.0
    auc = auc_curve.mean(-1)

    return auc_curve, auc


def get_auc_curve_per_seq(ave_success_rate_plot_overlap, valid_sequence):
    ave_success_rate_plot_overlap = ave_success_rate_plot_overlap[valid_sequence, :, :]
    auc_curve_per_seq = ave_success_rate_plot_overlap * 100.0

    return auc_curve_per_seq


def get_prec_curve(ave_success_rate_plot_center, valid_sequence, ignore_failure_seqs=False):
    ave_success_rate_plot_center = ave_success_rate_plot_center[valid_sequence, :, :]
    if ignore_failure_seqs:
        mask = ave_success_rate_plot_center.sum(-1) > 0
        mask = mask.unsqueeze(-1)
        ave_success_rate_plot_center = ave_success_rate_plot_center * mask.float()
        prec_curve = ave_success_rate_plot_center.sum(0) / mask.sum(0) * 100.0
    else:
        prec_curve = ave_success_rate_plot_center.mean(0) * 100.0
    prec_score = prec_curve[:, 20]

    return prec_curve, prec_score


def get_prec_curve_per_seq(ave_success_rate_plot_center, valid_sequence):
    ave_success_rate_plot_center = ave_success_rate_plot_center[valid_sequence, :, :]
    prec_curve_per_seq = ave_success_rate_plot_center * 100.0

    return prec_curve_per_seq


def plot_results(trackers, dataset, report_name, merge_results=False,
                 plot_types=('success'), force_evaluation=False, ignore_failure_seqs=True, plot_in_one_figure=False, **kwargs):
    """
    Plot results for the given trackers

    args:
        trackers - List of trackers to evaluate
        dataset - List of sequences to evaluate
        report_name - Name of the folder in env_settings.perm_mat_path where the computed results and plots are saved
        merge_results - If True, multiple random runs for a non-deterministic trackers are averaged
        plot_types - List of scores to display. Can contain 'success',
                    'prec' (precision), and 'norm_prec' (normalized precision)
        ignore_failure_seqs - If True, ignore sequences with all failures when calculating AUC and precision curves.
            In original PyTracking, the evaluation behavior is equivalent to setting ignore_failure_seqs to False.
    """
    # Load data
    plot_draw_styles = get_plot_draw_styles()

    # Load pre-computed results
    result_plot_path = None
    eval_data = check_and_load_precomputed_results(trackers, dataset, report_name, force_evaluation, **kwargs)

    # Merge results from multiple runs
    if merge_results:
        eval_data = merge_multiple_runs(eval_data)

    tracker_names = eval_data['trackers']

    valid_sequence = torch.tensor(eval_data['valid_sequence'], dtype=torch.bool)

    print('\nPlotting results over {} / {} sequences'.format(valid_sequence.long().sum().item(), valid_sequence.shape[0]))

    print('\nGenerating plots for: {}'.format(report_name))

    plot_data_dict = {}

    # ********************************  Success Plot **************************************
    if 'success' in plot_types:
        ave_success_rate_plot_overlap = torch.tensor(eval_data['ave_success_rate_plot_overlap'])

        # Index out valid sequences
        auc_curve, auc = get_auc_curve(ave_success_rate_plot_overlap, valid_sequence, ignore_failure_seqs)
        threshold_set_overlap = torch.tensor(eval_data['threshold_set_overlap'])

        success_plot_opts = {'plot_type': 'success', 'legend_loc': 'lower left', 'xlabel': 'Overlap threshold',
                             'ylabel': 'Overlap Precision [%]', 'xlim': (0, 1.0), 'ylim': (0, 100), 'title': 'Success plot'}
        plot_data_dict['success'] = {
            'y': auc_curve, 'x': threshold_set_overlap, 'scores': auc,
            'trackers': tracker_names, 'plot_draw_styles': plot_draw_styles, 
            'result_plot_path': result_plot_path, 'plot_opts': success_plot_opts

        }
        # plot_draw_save(auc_curve, threshold_set_overlap, auc, tracker_names, plot_draw_styles, result_plot_path, success_plot_opts)

    # ********************************  Precision Plot **************************************
    if 'prec' in plot_types:
        ave_success_rate_plot_center = torch.tensor(eval_data['ave_success_rate_plot_center'])

        # Index out valid sequences
        prec_curve, prec_score = get_prec_curve(ave_success_rate_plot_center, valid_sequence, ignore_failure_seqs)
        threshold_set_center = torch.tensor(eval_data['threshold_set_center'])

        precision_plot_opts = {'plot_type': 'precision', 'legend_loc': 'lower right',
                               'xlabel': 'Location error threshold [pixels]', 'ylabel': 'Distance Precision [%]',
                               'xlim': (0, 50), 'ylim': (0, 100), 'title': 'Precision plot'}
        plot_data_dict['prec'] = {
            'y': prec_curve, 'x': threshold_set_center, 'scores': prec_score,
            'trackers': tracker_names, 'plot_draw_styles': plot_draw_styles, 
            'result_plot_path': result_plot_path, 'plot_opts': precision_plot_opts
        }
        # plot_draw_save(prec_curve, threshold_set_center, prec_score, tracker_names, plot_draw_styles, result_plot_path, precision_plot_opts)

    # ********************************  Norm Precision Plot **************************************
    if 'norm_prec' in plot_types:
        ave_success_rate_plot_center_norm = torch.tensor(eval_data['ave_success_rate_plot_center_norm'])

        # Index out valid sequences
        norm_prec_curve, norm_prec_score = get_prec_curve(ave_success_rate_plot_center_norm, valid_sequence, ignore_failure_seqs)
        threshold_set_center_norm = torch.tensor(eval_data['threshold_set_center_norm'])

        norm_precision_plot_opts = {'plot_type': 'norm_precision', 'legend_loc': 'lower right',
                                    'xlabel': 'Location error threshold', 'ylabel': 'Distance Precision [%]',
                                    'xlim': (0, 0.5), 'ylim': (0, 100), 'title': 'Normalized Precision plot'}
        plot_data_dict['norm_prec'] = {
            'y': norm_prec_curve, 'x': threshold_set_center_norm, 'scores': norm_prec_score,
            'trackers': tracker_names, 'plot_draw_styles': plot_draw_styles, 
            'result_plot_path': result_plot_path, 'plot_opts': norm_precision_plot_opts
        }
        # plot_draw_save(norm_prec_curve, threshold_set_center_norm, norm_prec_score, tracker_names, plot_draw_styles, result_plot_path, norm_precision_plot_opts)

    if plot_in_one_figure:
        # Create a figure with multiple subplots
        num_plots = len(plot_data_dict)
        if num_plots > 0:
            # Set matplotlib parameters BEFORE creating the figure
            # Use the first plot's options or defaults to ensure consistency
            first_plot_opts = list(plot_data_dict.values())[0]['plot_opts']
            font_size = first_plot_opts.get('font_size', 12)
            font_size_axis = first_plot_opts.get('font_size_axis', 13)
            
            matplotlib.rcParams.update({'font.size': font_size})
            matplotlib.rcParams.update({'axes.titlesize': font_size_axis})
            matplotlib.rcParams.update({'axes.titleweight': 'black'})
            matplotlib.rcParams.update({'axes.labelsize': font_size_axis})
            matplotlib.rcParams.update({'font.family': 'Times New Roman'})
            
            # Calculate figure width based on number of plots (multiply by number of plots)
            # Default figure width is typically around 6-8 inches, we'll use 6 as base
            base_width = 6
            fig_width = base_width * num_plots
            
            # Create subplots in a single row (after setting rcParams)
            fig, axes = plt.subplots(1, num_plots, figsize=(fig_width, 6))
            
            # Handle case when there's only one subplot (axes is not a list)
            if num_plots == 1:
                axes = [axes]
            
            # Plot each subplot
            for idx, (plot_type, plot_data) in enumerate(plot_data_dict.items()):
                plot_draw_save(fig=fig, ax=axes[idx], **plot_data)
            
            # Apply tight_layout and save the combined figure
            fig.tight_layout()
            if result_plot_path is not None:
                tikzplotlib.save('{}/combined_plot.tex'.format(result_plot_path))
                fig.savefig('{}/combined_plot.pdf'.format(result_plot_path), dpi=300, format='pdf', transparent=True)
            plt.draw()
    else:
        for plot_type, plot_data in plot_data_dict.items():
            plot_draw_save(**plot_data)
    plt.show()


def generate_formatted_report(row_labels, scores, table_name=''):
    name_width = max([len(d) for d in row_labels] + [len(table_name)]) + 5
    min_score_width = 10

    report_text = '\n{label: <{width}} |'.format(label=table_name, width=name_width)

    score_widths = [max(min_score_width, len(k) + 3) for k in scores.keys()]

    for s, s_w in zip(scores.keys(), score_widths):
        report_text = '{prev} {s: <{width}} |'.format(prev=report_text, s=s, width=s_w)

    report_text = '{prev}\n'.format(prev=report_text)

    for trk_id, d_name in enumerate(row_labels):
        # display name
        report_text = '{prev}{tracker: <{width}} |'.format(prev=report_text, tracker=d_name,
                                                           width=name_width)
        for (score_type, score_value), s_w in zip(scores.items(), score_widths):
            report_text = '{prev} {score: <{width}} |'.format(prev=report_text,
                                                              score='{:0.2f}'.format(score_value[trk_id].item()),
                                                              width=s_w)
        report_text = '{prev}\n'.format(prev=report_text)

    return report_text


def print_results(trackers, dataset, report_name, merge_results=False,
                  plot_types=('success'), **kwargs):
    """ Print the results for the given trackers in a formatted table
    args:
        trackers - List of trackers to evaluate
        dataset - List of sequences to evaluate
        report_name - Name of the folder in env_settings.perm_mat_path where the computed results and plots are saved
        merge_results - If True, multiple random runs for a non-deterministic trackers are averaged
        plot_types - List of scores to display. Can contain 'success' (prints AUC, OP50, and OP75 scores),
                    'prec' (prints precision score), and 'norm_prec' (prints normalized precision score)
    """
    # Load pre-computed results
    eval_data = check_and_load_precomputed_results(trackers, dataset, report_name, **kwargs)

    # Merge results from multiple runs
    if merge_results:
        eval_data = merge_multiple_runs(eval_data)

    tracker_names = eval_data['trackers']
    valid_sequence = torch.tensor(eval_data['valid_sequence'], dtype=torch.bool)

    print('\nReporting results over {} / {} sequences'.format(valid_sequence.long().sum().item(), valid_sequence.shape[0]))

    scores = {}

    # ********************************  Success Plot **************************************
    if 'success' in plot_types:
        threshold_set_overlap = torch.tensor(eval_data['threshold_set_overlap'])
        ave_success_rate_plot_overlap = torch.tensor(eval_data['ave_success_rate_plot_overlap'])

        # Index out valid sequences
        auc_curve, auc = get_auc_curve(ave_success_rate_plot_overlap, valid_sequence)
        scores['AUC'] = auc
        scores['OP50'] = auc_curve[:, threshold_set_overlap == 0.50]
        scores['OP75'] = auc_curve[:, threshold_set_overlap == 0.75]

    # ********************************  Precision Plot **************************************
    if 'prec' in plot_types:
        ave_success_rate_plot_center = torch.tensor(eval_data['ave_success_rate_plot_center'])

        # Index out valid sequences
        prec_curve, prec_score = get_prec_curve(ave_success_rate_plot_center, valid_sequence)
        scores['Precision'] = prec_score

    # ********************************  Norm Precision Plot *********************************
    if 'norm_prec' in plot_types:
        ave_success_rate_plot_center_norm = torch.tensor(eval_data['ave_success_rate_plot_center_norm'])

        # Index out valid sequences
        norm_prec_curve, norm_prec_score = get_prec_curve(ave_success_rate_plot_center_norm, valid_sequence)
        scores['Norm Precision'] = norm_prec_score

    # Print
    tracker_disp_names = [get_tracker_display_name(trk) for trk in tracker_names]
    report_text = generate_formatted_report(tracker_disp_names, scores, table_name=report_name)
    print(report_text)


def plot_got_success(trackers, report_name):
    """ Plot success plot for GOT-10k dataset using the json reports.
    Save the json reports from http://got-10k.aitestunion.com/leaderboard in the directory set to
    env_settings.got_reports_path

    The tracker name in the experiment file should be set to the name of the report file for that tracker,
    e.g. DiMP50_report_2019_09_02_15_44_25 if the report is name DiMP50_report_2019_09_02_15_44_25.json

    args:
        trackers - List of trackers to evaluate
        report_name - Name of the folder in env_settings.perm_mat_path where the computed results and plots are saved
    """
    # Load data
    settings = env_settings()
    plot_draw_styles = get_plot_draw_styles()

    result_plot_path = os.path.join(settings.result_plot_path, report_name)

    auc_curve = torch.zeros((len(trackers), 101))
    scores = torch.zeros(len(trackers))

    # Load results
    tracker_names = []
    for trk_id, trk in enumerate(trackers):
        json_path = '{}/{}.json'.format(settings.got_reports_path, trk.name)

        if os.path.isfile(json_path):
            with open(json_path, 'r') as f:
                eval_data = json.load(f)
        else:
            raise Exception('Report not found {}'.format(json_path))

        if len(eval_data.keys()) > 1:
            raise Exception

        # First field is the tracker name. Index it out
        eval_data = eval_data[list(eval_data.keys())[0]]
        if 'succ_curve' in eval_data.keys():
            curve = eval_data['succ_curve']
            ao = eval_data['ao']
        elif 'overall' in eval_data.keys() and 'succ_curve' in eval_data['overall'].keys():
            curve = eval_data['overall']['succ_curve']
            ao = eval_data['overall']['ao']
        else:
            raise Exception('Invalid JSON file {}'.format(json_path))

        auc_curve[trk_id, :] = torch.tensor(curve) * 100.0
        scores[trk_id] = ao * 100.0

        tracker_names.append({'name': trk.name, 'param': trk.parameter_name, 'run_id': trk.run_id,
                              'disp_name': trk.display_name})

    threshold_set_overlap = torch.arange(0.0, 1.01, 0.01, dtype=torch.float64)

    success_plot_opts = {'plot_type': 'success', 'legend_loc': 'lower left', 'xlabel': 'Overlap threshold',
                         'ylabel': 'Overlap Precision [%]', 'xlim': (0, 1.0), 'ylim': (0, 100), 'title': 'Success plot'}
    plot_draw_save(auc_curve, threshold_set_overlap, scores, tracker_names, plot_draw_styles, result_plot_path,
                   success_plot_opts)
    plt.show()


def print_per_sequence_results(trackers, dataset, report_name, merge_results=False,
                               filter_criteria=None, **kwargs):
    """ Print per-sequence results for the given trackers. Additionally, the sequences to list can be filtered using
    the filter criteria.

    args:
        trackers - List of trackers to evaluate
        dataset - List of sequences to evaluate
        report_name - Name of the folder in env_settings.perm_mat_path where the computed results and plots are saved
        merge_results - If True, multiple random runs for a non-deterministic trackers are averaged
        filter_criteria - Filter sequence results which are reported. Following modes are supported
                        None: No filtering. Display results for all sequences in dataset
                        'ao_min': Only display sequences for which the minimum average overlap (AO) score over the
                                  trackers is less than a threshold filter_criteria['threshold']. This mode can
                                  be used to select sequences where at least one tracker performs poorly.
                        'ao_max': Only display sequences for which the maximum average overlap (AO) score over the
                                  trackers is less than a threshold filter_criteria['threshold']. This mode can
                                  be used to select sequences all tracker performs poorly.
                        'delta_ao': Only display sequences for which the performance of different trackers vary by at
                                    least filter_criteria['threshold'] in average overlap (AO) score. This mode can
                                    be used to select sequences where the behaviour of the trackers greatly differ
                                    between each other.
    """
    # Load pre-computed results
    eval_data = check_and_load_precomputed_results(trackers, dataset, report_name, **kwargs)

    # Merge results from multiple runs
    if merge_results:
        eval_data = merge_multiple_runs(eval_data)

    tracker_names = eval_data['trackers']
    valid_sequence = torch.tensor(eval_data['valid_sequence'], dtype=torch.bool)
    sequence_names = eval_data['sequences']
    avg_overlap_all = torch.tensor(eval_data['avg_overlap_all']) * 100.0

    # Filter sequences
    if filter_criteria is not None:
        if filter_criteria['mode'] == 'ao_min':
            min_ao = avg_overlap_all.min(dim=1)[0]
            valid_sequence = valid_sequence & (min_ao < filter_criteria['threshold'])
        elif filter_criteria['mode'] == 'ao_max':
            max_ao = avg_overlap_all.max(dim=1)[0]
            valid_sequence = valid_sequence & (max_ao < filter_criteria['threshold'])
        elif filter_criteria['mode'] == 'delta_ao':
            min_ao = avg_overlap_all.min(dim=1)[0]
            max_ao = avg_overlap_all.max(dim=1)[0]
            valid_sequence = valid_sequence & ((max_ao - min_ao) > filter_criteria['threshold'])
        else:
            raise Exception

    avg_overlap_all = avg_overlap_all[valid_sequence, :]
    sequence_names = [s + ' (ID={})'.format(i) for i, (s, v) in enumerate(zip(sequence_names, valid_sequence.tolist())) if v]

    tracker_disp_names = [get_tracker_display_name(trk) for trk in tracker_names]

    scores_per_tracker = {k: avg_overlap_all[:, i] for i, k in enumerate(tracker_disp_names)}
    report_text = generate_formatted_report(sequence_names, scores_per_tracker)

    print(report_text)


def save_per_sequence_results_to_excel(trackers, dataset, report_name, save_excel_file, merge_results=False,
                                       filter_criteria=None, **kwargs):
    """ Print per-sequence results for the given trackers. Additionally, the sequences to list can be filtered using
    the filter criteria.

    args:
        trackers - List of trackers to evaluate
        dataset - List of sequences to evaluate
        report_name - Name of the folder in env_settings.perm_mat_path where the computed results and plots are saved
        merge_results - If True, multiple random runs for a non-deterministic trackers are averaged
        filter_criteria - Filter sequence results which are reported. Following modes are supported
                        None: No filtering. Display results for all sequences in dataset
                        'ao_min': Only display sequences for which the minimum average overlap (AO) score over the
                                  trackers is less than a threshold filter_criteria['threshold']. This mode can
                                  be used to select sequences where at least one tracker performs poorly.
                        'ao_max': Only display sequences for which the maximum average overlap (AO) score over the
                                  trackers is less than a threshold filter_criteria['threshold']. This mode can
                                  be used to select sequences all tracker performs poorly.
                        'delta_ao': Only display sequences for which the performance of different trackers vary by at
                                    least filter_criteria['threshold'] in average overlap (AO) score. This mode can
                                    be used to select sequences where the behaviour of the trackers greatly differ
                                    between each other.
    """
    # Load pre-computed results
    eval_data = check_and_load_precomputed_results(trackers, dataset, report_name, **kwargs)

    # Merge results from multiple runs
    if merge_results:
        eval_data = merge_multiple_runs(eval_data)

    tracker_names = eval_data['trackers']
    valid_sequence = torch.tensor(eval_data['valid_sequence'], dtype=torch.bool)
    sequence_names = eval_data['sequences']
    avg_overlap_all = torch.tensor(eval_data['avg_overlap_all']) * 100.0

    # Filter sequences
    if filter_criteria is not None:
        if filter_criteria['mode'] == 'ao_min':
            min_ao = avg_overlap_all.min(dim=1)[0]
            valid_sequence = valid_sequence & (min_ao < filter_criteria['threshold'])
        elif filter_criteria['mode'] == 'ao_max':
            max_ao = avg_overlap_all.max(dim=1)[0]
            valid_sequence = valid_sequence & (max_ao < filter_criteria['threshold'])
        elif filter_criteria['mode'] == 'delta_ao':
            min_ao = avg_overlap_all.min(dim=1)[0]
            max_ao = avg_overlap_all.max(dim=1)[0]
            valid_sequence = valid_sequence & ((max_ao - min_ao) > filter_criteria['threshold'])
        else:
            raise Exception

    scores = {}

    # ********************************  Success Plot **************************************
    threshold_set_overlap = torch.tensor(eval_data['threshold_set_overlap'])
    ave_success_rate_plot_overlap = torch.tensor(eval_data['ave_success_rate_plot_overlap'])

    # Index out valid sequences
    auc_curve_per_seq = get_auc_curve_per_seq(ave_success_rate_plot_overlap, valid_sequence)  # shape: [num_seq, num_trackers, num_thresholds]
    auc_per_seq = auc_curve_per_seq.mean(-1) # shape: [num_seq, num_trackers]
    op50_per_seq = auc_curve_per_seq[:, :, threshold_set_overlap == 0.50].squeeze(-1)
    op75_per_seq = auc_curve_per_seq[:, :, threshold_set_overlap == 0.75].squeeze(-1)

    # ********************************  Precision Plot **************************************
    ave_success_rate_plot_center = torch.tensor(eval_data['ave_success_rate_plot_center'])

    # Index out valid sequences
    prec_curve_per_seq = get_prec_curve_per_seq(ave_success_rate_plot_center, valid_sequence)
    prec_per_seq = prec_curve_per_seq[:, :, 20].squeeze(-1)

    # ********************************  Norm Precision Plot *********************************
    ave_success_rate_plot_center_norm = torch.tensor(eval_data['ave_success_rate_plot_center_norm'])

    # Index out valid sequences
    prec_curve_per_seq = get_prec_curve_per_seq(ave_success_rate_plot_center_norm, valid_sequence)
    norm_prec_per_seq = prec_curve_per_seq[:, :, 20].squeeze(-1)

    # ********************************  Per sequence overlap *********************************
    avg_overlap_per_seq = avg_overlap_all[valid_sequence, :]
    
    # ********************************  Per sequence FPS *********************************
    fps_per_seq = torch.tensor(eval_data['fps_all'])[valid_sequence, :]  # shape: [num_seq, num_trackers]
    
    # ********************************  Other info per sequence *********************************
    time_per_frame_per_seq = torch.tensor(eval_data['time_per_frame_all'])[valid_sequence, :]  # shape: [num_seq, num_trackers]
    x_event_num_per_segment_per_seq = torch.tensor(eval_data['x_event_num_per_segment_all'])[valid_sequence, :]  # shape: [num_seq, num_trackers]
    x_event_time_per_segment_per_seq = torch.tensor(eval_data['x_event_time_per_segment_all'])[valid_sequence, :]  # shape: [num_seq, num_trackers]
    x_event_rate_per_seq = torch.tensor(eval_data['x_event_rate_all'])[valid_sequence, :]  # shape: [num_seq, num_trackers]
    encoder_time_per_segment_per_seq = torch.tensor(eval_data['encoder_time_per_segment_all'])[valid_sequence, :]  # shape: [num_seq, num_trackers]
    decoder_time_per_segment_per_seq = torch.tensor(eval_data['decoder_time_per_segment_all'])[valid_sequence, :]  # shape: [num_seq, num_trackers]
    
    # sequence_names = [s + ' (ID={})'.format(i) for i, (s, v) in enumerate(zip(sequence_names, valid_sequence.tolist())) if v]
    sequence_names = [s for i, (s, v) in enumerate(zip(sequence_names, valid_sequence.tolist())) if v]

    tracker_disp_names = [get_tracker_display_name(trk) for trk in tracker_names]
    
    def highlight_top3(s):
        if len(s) < 3:
            return [''] * len(s)
        else:
            colors = ['color: red', 'color: green', 'color: blue']
            is_max = s == s.nlargest(3).iloc[0]
            is_second = s == s.nlargest(3).iloc[1]
            is_third = s == s.nlargest(3).iloc[2]
            
            style = []
            for idx, val in enumerate(s):
                if is_max[idx]:
                    style.append(colors[0])
                elif is_second[idx]:
                    style.append(colors[1])
                elif is_third[idx]:
                    style.append(colors[2])
                else:
                    style.append('')
        return style
    
    def highlight_low3(s):
        if len(s) < 3:
            return [''] * len(s)
        else:
            colors = ['color: red', 'color: green', 'color: blue']
            is_min = s == s.nsmallest(3).iloc[0]
            is_second = s == s.nsmallest(3).iloc[1]
            is_third = s == s.nsmallest(3).iloc[2]
            
            style = []
            for idx, val in enumerate(s):
                if is_min[idx]:
                    style.append(colors[0])
                elif is_second[idx]:
                    style.append(colors[1])
                elif is_third[idx]:
                    style.append(colors[2])
                else:
                    style.append('')
        return style
    
    # Save (auc_per_seq, op50_per_seq, op75_per_seq, prec_per_seq, norm_prec_per_seq, avg_overlap_per_seq, fps_per_seq) to excel's different sheets, each sheet like:
    # |     | Tracker 1 | Tracker 2 | ... | Tracker N |
    # |Seq 1|           |           |     |           |
    # ...
    # |Avg  |           |           |     |           |  # Average over all sequences per tracker
    with pd.ExcelWriter(save_excel_file) as writer:
        # Save AUC per sequence
        df_auc = pd.DataFrame(auc_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_auc.loc['Avg'] = df_auc.mean()
        df_auc = df_auc.style.apply(highlight_top3, axis=1)
        df_auc.to_excel(writer, sheet_name='AUC')

        # Save OP50 per sequence
        df_op50 = pd.DataFrame(op50_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_op50.loc['Avg'] = df_op50.mean()
        df_op50 = df_op50.style.apply(highlight_top3, axis=1)
        df_op50.to_excel(writer, sheet_name='OP50')

        # Save OP75 per sequence
        df_op75 = pd.DataFrame(op75_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_op75.loc['Avg'] = df_op75.mean()
        df_op75 = df_op75.style.apply(highlight_top3, axis=1)
        df_op75.to_excel(writer, sheet_name='OP75')

        # Save Precision per sequence
        df_prec = pd.DataFrame(prec_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_prec.loc['Avg'] = df_prec.mean()
        df_prec = df_prec.style.apply(highlight_top3, axis=1)
        df_prec.to_excel(writer, sheet_name='Precision')

        # Save Norm Precision per sequence
        df_norm_prec = pd.DataFrame(norm_prec_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_norm_prec.loc['Avg'] = df_norm_prec.mean()
        df_norm_prec = df_norm_prec.style.apply(highlight_top3, axis=1)
        df_norm_prec.to_excel(writer, sheet_name='Norm Precision')

        # Save Average Overlap per sequence
        df_avg_overlap = pd.DataFrame(avg_overlap_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_avg_overlap.loc['Avg'] = df_avg_overlap.mean()
        df_avg_overlap = df_avg_overlap.style.apply(highlight_top3, axis=1)
        df_avg_overlap.to_excel(writer, sheet_name='Average Overlap')

        # Save FPS per sequence
        df_fps = pd.DataFrame(fps_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_fps.loc['Avg'] = df_fps.mean()
        df_fps = df_fps.style.apply(highlight_top3, axis=1)
        df_fps.to_excel(writer, sheet_name='FPS')
        
        # Save Time per frame per sequence
        df_time_per_frame = pd.DataFrame(time_per_frame_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_time_per_frame.loc['Avg'] = df_time_per_frame.mean()
        df_time_per_frame = df_time_per_frame.style.apply(highlight_low3, axis=1)
        df_time_per_frame.to_excel(writer, sheet_name='Time per frame')
        
        # Save x event number per segment per sequence
        df_x_event_num_per_segment = pd.DataFrame(x_event_num_per_segment_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_x_event_num_per_segment.loc['Avg'] = df_x_event_num_per_segment.mean()
        df_x_event_num_per_segment = df_x_event_num_per_segment.style.apply(highlight_top3, axis=1)
        df_x_event_num_per_segment.to_excel(writer, sheet_name='x event number per segment')
        
        # Save x event time per segment per sequence
        df_x_event_time_per_segment = pd.DataFrame(x_event_time_per_segment_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_x_event_time_per_segment.loc['Avg'] = df_x_event_time_per_segment.mean()
        df_x_event_time_per_segment = df_x_event_time_per_segment.style.apply(highlight_low3, axis=1)
        df_x_event_time_per_segment.to_excel(writer, sheet_name='x event time per segment')
        
        # Save x event rate per sequence
        df_x_event_rate = pd.DataFrame(x_event_rate_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_x_event_rate.loc['Avg'] = df_x_event_rate.mean()
        df_x_event_rate = df_x_event_rate.style.apply(highlight_top3, axis=1)
        df_x_event_rate.to_excel(writer, sheet_name='x event rate')
        
        # Save encoder time per segment per sequence
        df_encoder_time_per_segment = pd.DataFrame(encoder_time_per_segment_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_encoder_time_per_segment.loc['Avg'] = df_encoder_time_per_segment.mean()
        df_encoder_time_per_segment = df_encoder_time_per_segment.style.apply(highlight_low3, axis=1)
        df_encoder_time_per_segment.to_excel(writer, sheet_name='encoder time per segment')
        
        # Save decoder time per segment per sequence
        df_decoder_time_per_segment = pd.DataFrame(decoder_time_per_segment_per_seq.numpy(), index=sequence_names, columns=tracker_disp_names)
        df_decoder_time_per_segment.loc['Avg'] = df_decoder_time_per_segment.mean()
        df_decoder_time_per_segment = df_decoder_time_per_segment.style.apply(highlight_low3, axis=1)
        df_decoder_time_per_segment.to_excel(writer, sheet_name='decoder time per segment')
    
    print('Results saved to {}'.format(save_excel_file))


def print_results_per_attribute(trackers, datasets, report_name, merge_results=False, verbose=False, **kwargs):
    """ Print per-attribute results for the given trackers.

        args:
            trackers - List of trackers to evaluate
            datasets - Dict of sequences to evaluate, each list of sequences corresponds to one attribute.
            report_name - Name of the folder in env_settings.perm_mat_path where the computed results and plots are saved
            merge_results - If True, multiple random runs for a non-deterministic trackers are averaged
            mode - 'short' or 'long' prints either full or abbreviated attribute names in table
    """
    scores = {}

    for name, dataset in datasets.items():
        # Load pre-computed results
        eval_data = check_and_load_precomputed_results(trackers, dataset, report_name, verbose=verbose, **kwargs)

        # Merge results from multiple runs
        if merge_results:
            eval_data = merge_multiple_runs(eval_data)

        tracker_names = eval_data['trackers']
        valid_sequence = torch.tensor(eval_data['valid_sequence'], dtype=torch.bool)

        # ********************************  Success Plot **************************************
        ave_success_rate_plot_overlap = torch.tensor(eval_data['ave_success_rate_plot_overlap'])

        # Index out valid sequences
        auc_curve, auc = get_auc_curve(ave_success_rate_plot_overlap, valid_sequence)
        scores[name] = auc

    tracker_disp_names = [get_tracker_display_name(trk) for trk in tracker_names]
    report_text = generate_formatted_report(tracker_disp_names, scores, table_name=report_name)
    print(report_text)

    return scores, tracker_disp_names


def plot_attributes_radar(trackers, datasets, report_name, merge_results=False, plot_opts=None, verbose=False, **kwargs):

    if plot_opts is None:
        plot_opts = {}

    # Load data
    settings = env_settings()
    result_plot_path = os.path.join(settings.result_plot_path, report_name)

    plot_draw_styles = get_plot_draw_styles()

    scores = {}

    for name, dataset in datasets.items():
        # Load pre-computed results
        eval_data = check_and_load_precomputed_results(trackers, dataset, report_name, verbose=verbose, **kwargs)

        # Merge results from multiple runs
        if merge_results:
            eval_data = merge_multiple_runs(eval_data)

        valid_sequence = torch.tensor(eval_data['valid_sequence'], dtype=torch.bool)

        # ********************************  Success Plot **************************************
        ave_success_rate_plot_overlap = torch.tensor(eval_data['ave_success_rate_plot_overlap'])

        # Index out valid sequences
        auc_curve, auc = get_auc_curve(ave_success_rate_plot_overlap, valid_sequence)
        scores[name] = auc

    tracker_names = eval_data['trackers']

    plot_radar_draw_save(scores, tracker_names, plot_draw_styles, result_plot_path, plot_opts)


def plot_radar_draw_save(scores, trackers, plot_draw_styles, result_plot_path, plot_opts):
    # Plot settings
    font_size = plot_opts.get('font_size', 12)
    font_size_axis = plot_opts.get('font_size_axis', 13)
    line_width = plot_opts.get('line_width', 2)
    marker_size = plot_opts.get('marker_size', 5)
    marker = plot_opts.get('marker', 'o')
    bbox_to_anchor = plot_opts.get('bbox_to_anchor', (0.5, -0.2))
    font_size_legend = plot_opts.get('font_size_legend', 13)
    handlelength = plot_opts.get('handlelength', 1)
    yticks = plot_opts.get('yticks', [20, 40, 60])
    legend_loc = plot_opts.get('legend_loc', 'upper center')
    ylim = plot_opts.get('ylim', [0, 75])
    tick_pad = plot_opts.get('tick_pad', 10)

    matplotlib.rcParams.update({'font.size': font_size})
    matplotlib.rcParams.update({'axes.titlesize': font_size_axis})
    matplotlib.rcParams.update({'axes.titleweight': 'black'})
    matplotlib.rcParams.update({'axes.labelsize': font_size_axis})
    matplotlib.rcParams["legend.labelspacing"] = 0.3
    matplotlib.rcParams["legend.borderpad"] = 0.3

    fig, ax = plt.subplots()
    ax = plt.subplot(111, polar=True)

    # number of variable
    attributes = list(scores.keys())
    N = len(attributes)

    # What will be the angle of each axis in the plot? (we divide the plot / number of variable)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]

    avg_score_per_tracker = torch.Tensor([torch.mean(torch.Tensor([scores[a][i] for a in attributes])) for i in range(len(trackers))])

    x_tick_labels = []
    for att in attributes:
        x_tick_labels.append('\n'.join(att.split(' ')))

    # Draw one axe per variable + add labels
    ax.set_thetagrids(torch.Tensor(angles[:-1]) / (2 * math.pi) * 360, labels=x_tick_labels)
    ax.xaxis.set_tick_params(pad=tick_pad)

    # Draw ylabels
    ax.set_rlabel_position(0)
    ax.set_yticks(yticks)
    ax.set_ylim(ylim)
    ax.tick_params(axis='y', colors='grey')
    plt.setp(ax.spines.values(), color='grey')

    index_sort = avg_score_per_tracker.argsort(descending=False)

    plotted_lines = []
    legend_text = []

    for id, id_sort in enumerate(index_sort):
        # We are going to plot the first line of the data frame.
        # But we need to repeat the first value to close the circular graph:
        values = [scores[att][id_sort] for att in attributes]
        values += values[:1]

        tracker = trackers[id_sort]
        disp_name = get_tracker_display_name(tracker)

        # Plot data
        line = ax.plot(angles, values, linewidth=line_width, markersize=marker_size, marker=marker,
                       color=plot_draw_styles[index_sort.numel() - id - 1]['color'],
                       linestyle=plot_draw_styles[index_sort.numel() - id - 1]['line_style'])

        plotted_lines.append(line[0])

        if len(disp_name) > 3 and disp_name[:3] == r'\bf':
            legend_text.append(r'$\mathbf{{{}}}$ $\mathbf{{[{:.1f}]}}$'.format(disp_name[3:], avg_score_per_tracker[id_sort]))
        else:
            legend_text.append('{} [{:.1f}]'.format(disp_name, avg_score_per_tracker[id_sort]))


    ax.legend(plotted_lines[::-1], legend_text[::-1], loc=legend_loc, fancybox=False, edgecolor='black',
              fontsize=font_size_legend, framealpha=1.0, handlelength=handlelength, handletextpad=0.3,
              bbox_to_anchor=bbox_to_anchor, ncol=min(len(trackers), 3))

    fig.tight_layout()
    fig.savefig('{}/radar_plot.pdf'.format(result_plot_path), dpi=300, format='pdf', transparent=True,
                bbox_inches='tight')
    plt.draw()
