import pandas as pd
import numpy as np
from .PlaylistHelper import PlaylistHelper
from .Config import Config
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

class PlaylistComparisonHelper:
    """
    A class to create visualizations that compare two playlists, each 
    containing song name, featuring artists, and number of listens.
    """

    def __init__(self, filename_a: Path, filename_b: Path, cfg: Config):
        self.playlist_a:PlaylistHelper = PlaylistHelper(filename_a, cfg)
        self.playlist_b:PlaylistHelper = PlaylistHelper(filename_b, cfg)
        self.cfg:Config = cfg

        self.pl_a_name = cfg.pl_a_name
        self.pl_b_name = cfg.pl_b_name

        self.pl_a_color = cfg.pl_a_color
        self.pl_b_color = cfg.pl_b_color
        self.pl_a_txt_color = cfg.pl_a_txt_color
        self.pl_b_txt_color = cfg.pl_b_txt_color

        return


    def metric_summary_statistics(self):
        """
        Plot summary statistics for both playlists and their overlap.

        Returns:
            fig: Matplotlib figure.
            axes: Array of three Matplotlib axes.
        """

        stats = self._prepare_summary_statistics()

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(13, 4),
            gridspec_kw={"width_ratios": [1, 1.2, 1]},
        )

        txt_colors = [
            self.pl_a_color, "black", self.pl_b_color,
        ]

        for color, ax, (section, section_stats) in zip(txt_colors, axes, stats.items()):

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")

            # Section heading.
            ax.text(
                0.05,
                0.95,
                section,
                fontsize=13,
                fontweight="bold",
                ha="left",
                va="top",
                color=color,
            )

            # Subtle separator beneath the heading.
            ax.plot(
                [0.05, 0.95],
                [0.82, 0.82],
                color="0.8",
                linewidth=1,
            )

            # Position the statistics evenly within the panel.
            y_positions = np.linspace(
                0.70,
                0.22,
                len(section_stats),
            )

            for (label, value), y in zip(section_stats.items(), y_positions):

                # Format the value for display.
                if value is None:
                    display_value = "N/A"
                elif "Jaccard" in label:
                    display_value = f"{value:.1%}"
                else:
                    display_value = f"{value:,.0f}"

                ax.text(
                    0.05,
                    y,
                    label,
                    fontsize=10,
                    ha="left",
                    va="center",
                    color=color,
                )

                ax.text(
                    0.95,
                    y,
                    display_value,
                    fontsize=12,
                    fontweight="bold",
                    ha="right",
                    va="center",
                    color=color,
                )

        fig.tight_layout()

        return fig, axes


    def metric_top_songs(self):
        """
        Display side-by-side horizontal bar charts of each playlist's
        most-played songs.

        Song titles and contributing artist names appear inside bars.
        Both charts use the same horizontal axis limits.

        Returns:
            fig: Matplotlib figure.
            axes: Array containing the two Matplotlib axes.
        """

        top_songs = self._prepare_top_songs()

        plot_configs = [
            {
                "key": "playlist_a",
                "name": self.pl_a_name,
                "color": self.pl_a_color,
                "txt_color": self.pl_a_txt_color,
            },
            {
                "key": "playlist_b",
                "name": self.pl_b_name,
                "color": self.pl_b_color,
                "txt_color": self.pl_b_txt_color,
            },
        ]

        # Determine the largest listen count across both playlists.
        max_listens = max(
            (
                df["Number Listens"].max()
                for df in top_songs.values()
                if not df.empty
            ),
            default=0,
        )

        x_max = max(1, float(max_listens) * 1.12)

        # Determine the initial figure height.
        max_songs = max(
            len(df) for df in top_songs.values()
        )

        fig, axes = plt.subplots(
            nrows=1,
            ncols=2,
            figsize=(14, max(4.5, 0.4 * max_songs + 2)),
            gridspec_kw={"width_ratios": [1, 1]},
        )

        fig.suptitle(
            f"Top {self.cfg.num_top_songs_shared} Most-Played Songs",
            fontsize=14,
            fontweight="bold",
        )

        text_objects = []

        label_x = 2

        # Create both horizontal bar charts.
        for ax, plot_cfg in zip(axes, plot_configs):

            plot_df = top_songs[plot_cfg["key"]]

            ax.set_title(plot_cfg["name"])
            ax.set_xlabel("Number of Listens")

            ax.tick_params(
                axis="y",
                left=False,
                labelleft=False,
            )

            ax.set_xlim(0, x_max)

            if plot_df.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No songs available",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
                continue

            y_positions = range(len(plot_df))

            bars = ax.barh(
                y_positions,
                plot_df["Number Listens"],
                color=plot_cfg["color"],
            )

            # Add song and artist labels inside the bars.
            for bar, song, artists in zip(
                bars,
                plot_df["Song"],
                plot_df["Artists"],
            ):

                label_text = f"{song} - {artists}"

                text_obj = ax.text(
                    label_x,
                    bar.get_y() + bar.get_height() / 2,
                    label_text,
                    va="center",
                    ha="left",
                    color=plot_cfg["txt_color"],
                    fontsize=9,
                )

                text_objects.append((ax, bar, text_obj, label_text))

            # Display listen counts at the end of each bar.
            ax.bar_label(
                bars,
                labels=[
                    f"{value:,.0f}"
                    for value in plot_df["Number Listens"]
                ],
                padding=4,
            )

            # Improve readability.
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        # Wrap labels to fit inside their respective bars.
        max_iterations = 10
        converged = False

        for _ in range(max_iterations):

            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()

            required_scale = 1.0

            for ax, bar, text_obj, original_text in text_objects:

                # Restore the original label before recalculating its wrapping.
                text_obj.set_text(original_text)

                y = bar.get_y() + bar.get_height() / 2

                # Determine available space between the label's starting
                # position and the end of its bar.
                x_start = ax.transData.transform(
                    (label_x, y)
                )[0]

                x_end = ax.transData.transform(
                    (bar.get_width(), y)
                )[0]

                available_width = max(
                    1,
                    x_end - x_start - 4,
                )

                # Wrap the label.
                self.playlist_a._wrap_text_to_width(
                    text_obj,
                    renderer,
                    available_width,
                )

                # Determine whether the figure needs to be enlarged vertically.
                bar_height = bar.get_window_extent(renderer).height
                text_height = text_obj.get_window_extent(renderer).height

                required_scale = max(
                    required_scale,
                    (text_height + 6) / bar_height,
                )

            if required_scale <= 1.0:
                converged = True
                break

            # Increase figure dimensions proportionally.
            fig_width, fig_height = fig.get_size_inches()

            scale = required_scale * 1.05

            fig.set_size_inches(
                fig_width * scale,
                fig_height * scale,
                forward=True,
            )

            fig.tight_layout(rect=(0, 0, 1, 0.93))

        if not converged and text_objects:
            raise RuntimeError(
                f"Text layout did not converge after {max_iterations} "
                f"iterations."
            )

        # Final layout and render.
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.canvas.draw()

        return fig, axes


    def metric_top_artists(self):
        """
        Display side-by-side horizontal bar charts of each playlist's
        top artists.

        The first row ranks artists by total attributed listens.
        The second row ranks artists by number of distinct tracks.

        Both playlists use the same horizontal scale within each row.

        Returns:
            fig: Matplotlib figure.
            axes: Two-dimensional array of Matplotlib axes.
        """

        top_artists = self._prepare_top_artists()

        playlist_configs = [
            {
                "key": "playlist_a",
                "name": self.pl_a_name,
                "color": self.pl_a_color,
                "txt_color": self.pl_a_txt_color,
            },
            {
                "key": "playlist_b",
                "name": self.pl_b_name,
                "color": self.pl_b_color,
                "txt_color": self.pl_b_txt_color,
            },
        ]

        metric_configs = [
            {
                "metric": "total_listens",
                "title": "Total Listens",
                "xlabel": "Total Attributed Listens",
            },
            {
                "metric": "track_count",
                "title": "Distinct Tracks",
                "xlabel": "Number of Distinct Tracks",
            },
        ]

        # Determine the maximum number of artists in any chart.
        max_artists = max(
            (
                len(top_artists[playlist_cfg["key"]][metric_cfg["metric"]])
                for playlist_cfg in playlist_configs
                for metric_cfg in metric_configs
            ),
            default=0,
        )

        fig, axes = plt.subplots(
            nrows=2,
            ncols=2,
            figsize=(14, max(7, 0.45 * max_artists * 2 + 3)),
        )

        fig.suptitle(
            f"Top {self.cfg.num_top_artists_shared} Artists",
            fontsize=15,
            fontweight="bold",
        )

        for row, metric_cfg in enumerate(metric_configs):

            metric = metric_cfg["metric"]

            # Determine a common horizontal limit for both playlists.
            max_value = max(
                (
                    df[metric].max()
                    for df in [
                        top_artists["playlist_a"][metric],
                        top_artists["playlist_b"][metric],
                    ]
                    if not df.empty
                ),
                default=0,
            )

            x_max = max(1, float(max_value) * 1.18)

            for col, playlist_cfg in enumerate(playlist_configs):

                ax = axes[row, col]

                plot_df = top_artists[playlist_cfg["key"]][metric]

                ax.set_title(
                    f"{playlist_cfg['name']} — {metric_cfg['title']}"
                )

                ax.set_xlabel(metric_cfg["xlabel"])

                ax.set_xlim(0, x_max)

                if plot_df.empty:

                    ax.text(
                        0.5,
                        0.5,
                        "No artists available",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                    )

                    ax.set_yticks([])

                else:

                    y_positions = np.arange(len(plot_df))

                    bars = ax.barh(
                        y_positions,
                        plot_df[metric],
                        color=playlist_cfg["color"],
                    )

                    # Display artist names along the y-axis.
                    ax.set_yticks(y_positions)
                    ax.set_yticklabels(
                        plot_df["Artist"],
                        fontsize=9,
                    )

                    # Put the highest-ranked artist at the top.
                    ax.invert_yaxis()

                    # Display counts at the end of each bar.
                    ax.bar_label(
                        bars,
                        labels=[
                            f"{value:,.0f}"
                            for value in plot_df[metric]
                        ],
                        padding=4,
                        fontsize=8,
                    )

                # Format the horizontal axis.
                ax.xaxis.set_major_locator(
                    MaxNLocator(nbins=6, integer=True)
                )

                ax.xaxis.set_major_formatter(
                    StrMethodFormatter("{x:,.0f}")
                )

                # Improve readability.
                ax.set_axisbelow(True)

                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

        fig.tight_layout(rect=(0, 0, 1, 0.95))

        return fig, axes


    def metric_shared_songs(self):
        """
        Compare shared songs by ranking and number of listens.

        The left axis compares playlist rankings, with rank 1 positioned
        on the right. The right axis compares listen counts.

        Both axes display the same selected songs in the same order.

        Returns:
            fig: Matplotlib figure.
            axes: Array containing the two Matplotlib axes.
        """

        shared_songs_df = self._prepare_shared_songs()

        num_songs = len(shared_songs_df)

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(14, max(4.5, 0.4 * num_songs + 2)),
            sharey=True,
            gridspec_kw={"width_ratios": [1, 1]},
        )

        axes[0].set_title("Shared Song Rankings")
        axes[1].set_title("Shared Song Listens")

        # Handle the case where no songs are shared.
        if shared_songs_df.empty:

            for ax in axes:
                ax.text(
                    0.5,
                    0.5,
                    "No shared songs found",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
                ax.set_axis_off()

            fig.tight_layout()

            return fig, axes

        # One horizontal position per song.
        y_positions = np.arange(num_songs)
        y_a = y_positions
        y_b = y_positions

        # Plot the dumbbell charts.
        for ax, column_a, column_b, color_a, color_b in [
            (axes[0], "rank_a", "rank_b", self.pl_a_color, self.pl_b_color),
            (axes[1], "listens_a", "listens_b", self.pl_a_color, self.pl_b_color),
        ]:
            ax.hlines(
                y=y_positions,
                xmin=shared_songs_df[[column_a, column_b]].min(axis=1),
                xmax=shared_songs_df[[column_a, column_b]].max(axis=1),
                color="0.7",
                linewidth=1.5,
                zorder=1,
            )

            # Playlist A markers.
            ax.scatter(
                shared_songs_df[column_a],
                y_a,
                color=color_a,
                marker="o",
                alpha=0.65,
                label=self.pl_a_name,
                zorder=2,
            )

            # Playlist B markers.
            ax.scatter(
                shared_songs_df[column_b],
                y_b,
                color=color_b,
                marker="s",
                alpha=0.65,
                label=self.pl_b_name,
                zorder=2,
            )

            ax.set_axisbelow(True)

        # Display song labels on the left axis only.
        axes[0].set_yticks(y_positions)
        axes[0].set_yticklabels(shared_songs_df["label"], fontsize=9)
        axes[1].tick_params(axis="y", labelleft=False)

        # Add vertical padding around the first and last songs.
        row_padding = 0.35

        axes[0].set_ylim(
            num_songs - 0.5 + row_padding,
            -0.5 - row_padding,
        )

        # Reverse the ranking axis so rank 1 is on the right.
        max_rank = max(
            len(self.playlist_a.songs_df),
            len(self.playlist_b.songs_df),
        )

        rank_padding = max(1, max_rank * 0.02)

        axes[0].set_xlim(
            max_rank + rank_padding,
            -rank_padding,
        )

        # Explicitly include rank 0 among the axis tick labels.
        rank_locator = MaxNLocator(nbins=6, integer=True)

        rank_ticks = rank_locator.tick_values(0, max_rank)
        rank_ticks = rank_ticks[
            (rank_ticks >= 0) & (rank_ticks <= max_rank)
        ]

        rank_ticks = np.unique(np.append(rank_ticks, 0))

        axes[0].set_xticks(rank_ticks)

        # Format listen counts as whole numbers.
        axes[1].xaxis.set_major_locator(
            MaxNLocator(nbins=6, integer=True)
        )
        axes[1].xaxis.set_major_formatter(
            StrMethodFormatter("{x:,.0f}")
        )

        axes[0].set_xlabel("Playlist Rank (1 = Most Played)")
        axes[1].set_xlabel("Number of Listens")

        # Add a shared legend.
        handles, labels = axes[0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            frameon=False,
        )

        fig.tight_layout(rect=(0, 0, 1, 0.93))

        return fig, axes


    def metric_shared_artists(self):
        """
        Compare shared artists by number of distinct tracks and total listens.

        The left axis compares artists by distinct track count.
        The right axis compares artists by total attributed listens.

        Returns:
            fig: Matplotlib figure.
            axes: Array containing the two Matplotlib axes.
        """

        shared_artists_df = self._prepare_shared_artists()

        num_artists = len(shared_artists_df)

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(14, max(4.5, 0.4 * num_artists + 2)),
            gridspec_kw={"width_ratios": [1, 1]},
        )

        axes[0].set_title("Shared Artists: Distinct Tracks")
        axes[1].set_title("Shared Artists: Total Listens")

        # Handle the case where no artists are shared.
        if shared_artists_df.empty:

            for ax in axes:
                ax.text(
                    0.5,
                    0.5,
                    "No shared artists found",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
                ax.set_axis_off()

            fig.tight_layout()

            return fig, axes

        # Define the data displayed in each panel.
        plot_configs = [
            {
                "ax": axes[0],
                "column_a": "track_count_a",
                "column_b": "track_count_b",
                "xlabel": "Number of Distinct Tracks",
                "color_a": self.pl_a_color,
                "color_b": self.pl_b_color,
            },
            {
                "ax": axes[1],
                "column_a": "total_listens_a",
                "column_b": "total_listens_b",
                "xlabel": "Number of Listens",
                "color_a": self.pl_a_color,
                "color_b": self.pl_b_color,
            },
        ]

        for plot_cfg in plot_configs:

            ax = plot_cfg["ax"]
            column_a = plot_cfg["column_a"]
            column_b = plot_cfg["column_b"]

            # Sort artists by their average count across both playlists.
            plot_df = shared_artists_df.assign(
                average_count=shared_artists_df[
                    [column_a, column_b]
                ].mean(axis=1)
            ).sort_values(
                ["average_count", "Artist"],
                ascending=[False, True],
                kind="stable",
            )

            y_positions = np.arange(len(plot_df))

            # Connecting lines.
            ax.hlines(
                y=y_positions,
                xmin=plot_df[[column_a, column_b]].min(axis=1),
                xmax=plot_df[[column_a, column_b]].max(axis=1),
                color="0.7",
                linewidth=1.5,
                zorder=1,
            )

            # Playlist A markers.
            ax.scatter(
                plot_df[column_a],
                y_positions,
                color=plot_cfg["color_a"],
                marker="o",
                alpha=0.65,
                label=self.pl_a_name,
                zorder=2,
            )

            # Playlist B markers.
            ax.scatter(
                plot_df[column_b],
                y_positions,
                color=plot_cfg["color_b"],
                marker="s",
                alpha=0.65,
                label=self.pl_b_name,
                zorder=2,
            )

            # Format the axis.
            ax.set_yticks(y_positions)
            ax.set_yticklabels(plot_df["Artist"], fontsize=9)

            # Start the horizontal axis at zero, with some right padding.
            max_count = plot_df[[column_a, column_b]].to_numpy().max()
            ax.set_xlim(0, max(1, max_count * 1.1))

            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=6, integer=True)
            )
            ax.xaxis.set_major_formatter(
                StrMethodFormatter("{x:,.0f}")
            )

            ax.set_xlabel(plot_cfg["xlabel"])

            ax.set_axisbelow(True)

            # Add padding around the first and last artists.
            row_padding = 0.35

            ax.set_ylim(
                len(plot_df) - 0.5 + row_padding,
                -0.5 - row_padding,
            )

        # Add a shared legend.
        handles, labels = axes[0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            frameon=False,
        )

        fig.tight_layout(rect=(0, 0, 1, 0.93))

        return fig, axes


    def metric_listening_dist(self):
        """
        Plot overlaid histograms comparing the distribution of listens
        per song in both playlists.

        Both histograms use identical bin boundaries. The y-axis
        represents the percentage of songs falling within each bin.

        Returns:
            fig: Matplotlib figure.
            ax: Matplotlib axes.
        """

        distribution = self._prepare_listening_dist()

        listens_a = distribution["listens_a"]
        listens_b = distribution["listens_b"]
        bin_edges = distribution["bin_edges"]

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.set_title("Distribution of Listens per Song")

        # Handle the case where neither playlist contains valid data.
        if not bin_edges.size:
            ax.text(
                0.5,
                0.5,
                "No listen data available",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )

            ax.set_axis_off()

            return fig, ax

        # Plot Playlist A.
        if listens_a.size:
            ax.hist(
                listens_a,
                bins=bin_edges,
                weights=np.full(
                    listens_a.size,
                    100 / listens_a.size,
                ),
                color=self.pl_a_color,
                alpha=0.5,
                label=self.pl_a_name,
            )

        # Plot Playlist B.
        if listens_b.size:
            ax.hist(
                listens_b,
                bins=bin_edges,
                weights=np.full(
                    listens_b.size,
                    100 / listens_b.size,
                ),
                color=self.pl_b_color,
                alpha=0.5,
                label=self.pl_b_name,
            )

        # Format the axes.
        ax.set_xlabel("Number of Listens")
        ax.set_ylabel("Songs per Bin (%)")

        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=7, integer=True)
        )
        ax.xaxis.set_major_formatter(
            StrMethodFormatter("{x:,.0f}")
        )

        ax.set_axisbelow(True)

        ax.legend(frameon=False)

        fig.tight_layout()

        return fig, ax


    def metric_song_listening_conc(self):
        """
        Compare cumulative listening concentration across both playlists.

        Each curve shows the cumulative percentage of total listens
        accounted for by the top N songs.

        Returns:
            fig: Matplotlib figure.
            ax: Matplotlib axes.
        """

        concentration = self._prepare_song_listening_conc()

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.set_title("Song Listening Concentration")

        # Plot each playlist's cumulative concentration curve.
        for key, playlist_name, color in [
            ("playlist_a", self.pl_a_name, self.pl_a_color),
            ("playlist_b", self.pl_b_name, self.pl_b_color),
        ]:

            concentration_df = concentration[key]

            if concentration_df.empty:
                continue

            # Include the origin so both curves begin at (0, 0).
            x = np.concatenate([
                [0],
                concentration_df["rank"].to_numpy(),
            ])

            y = np.concatenate([
                [0],
                concentration_df["cumulative_pct"].to_numpy(),
            ])

            ax.plot(
                x,
                y,
                marker="o",
                markersize=3,
                linewidth=1.8,
                color=color,
                label=playlist_name,
            )

        # Reference line for 50% of total listens.
        ax.axhline(
            50,
            color="0.5",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
            label="50% of listens",
        )

        # Format the axes.
        max_songs = max(
            len(self.playlist_a.songs_df),
            len(self.playlist_b.songs_df),
        )

        ax.set_xlim(0, max_songs)
        ax.set_ylim(0, 100)

        ax.set_xlabel("Number of Top Songs")
        ax.set_ylabel("Cumulative Share of Total Listens (%)")

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax.set_axisbelow(True)

        ax.legend(frameon=False)

        fig.tight_layout()

        return fig, ax


    def metric_artist_listening_conc(self):
        """
        Compare cumulative artist listening concentration across
        both playlists.

        Each curve shows the cumulative percentage of
        artist-attributed listens accounted for by the top N artists.

        Returns:
            fig: Matplotlib figure.
            ax: Matplotlib axes.
        """

        concentration = self._prepare_artist_listening_conc()

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.set_title("Artist Listening Concentration")

        plotted_data = False

        # Plot each playlist's cumulative concentration curve.
        for key, playlist_name, color in [
            ("playlist_a", self.pl_a_name, self.pl_a_color),
            ("playlist_b", self.pl_b_name, self.pl_b_color),
        ]:

            concentration_df = concentration[key]

            if (
                concentration_df.empty
                or concentration_df["cumulative_pct"].isna().all()
            ):
                continue

            # Include the origin.
            x = np.concatenate([
                [0],
                concentration_df["rank"].to_numpy(),
            ])

            y = np.concatenate([
                [0],
                concentration_df["cumulative_pct"].to_numpy(),
            ])

            ax.plot(
                x,
                y,
                marker="o",
                markersize=3,
                linewidth=1.8,
                color=color,
                label=playlist_name,
            )

            plotted_data = True

        # Handle the case where neither playlist has valid data.
        if not plotted_data:
            ax.text(
                0.5,
                0.5,
                "No artist listening data available",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )

            ax.set_axis_off()

            return fig, ax

        # Reference line for 50% of attributed listens.
        ax.axhline(
            50,
            color="0.5",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
            label="50% of listens",
        )

        # Format the axes.
        max_artists = max(
            len(self.playlist_a._prepare_artist_metrics()),
            len(self.playlist_b._prepare_artist_metrics()),
        )

        ax.set_xlim(0, max_artists)
        ax.set_ylim(0, 100)

        ax.set_xlabel("Number of Top Artists")
        ax.set_ylabel("Cumulative Share of Artist-Attributed Listens (%)")

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax.set_axisbelow(True)

        ax.legend(frameon=False)

        fig.tight_layout()

        return fig, ax


    def metric_shared_artist_songs(self):
        """
        Plot the top songs for the most prominent shared artists.

        Each artist has two side-by-side horizontal bar charts:
            - Playlist A's top songs
            - Playlist B's top songs

        Song titles and contributing artist names appear above their
        respective bars. Labels are wrapped to fit the chart width.

        The two charts for each artist share the same x-axis limits
        and vertical scale. Different artists may have different
        x-axis limits.

        Returns:
            fig: Matplotlib figure.
            axes: Two-dimensional array of Matplotlib axes.
        """

        shared_artist_songs_df = self._prepare_shared_artist_songs()

        # Handle the case where there are no shared artists.
        if shared_artist_songs_df.empty:

            fig, axes = plt.subplots(
                1,
                2,
                figsize=(12, 4),
                squeeze=False,
            )

            for ax in axes.flat:
                ax.text(
                    0.5,
                    0.5,
                    "No shared artists found",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
                ax.set_axis_off()

            fig.tight_layout()

            return fig, axes

        # Get selected artists in prominence order.
        artists_df = (
            shared_artist_songs_df[
                ["artist_order", "artist_key", "Artist"]
            ]
            .drop_duplicates("artist_key")
            .sort_values("artist_order")
            .reset_index(drop=True)
        )

        num_artists = len(artists_df)

        # Figure and GridSpec settings.
        figure_width = 16
        left = 0.045
        right = 0.99
        bottom = 0.06
        top = 0.87

        hspace = 0.50
        wspace = 0.10

        fig = plt.figure(figsize=(figure_width, 6))

        gs = fig.add_gridspec(
            nrows=num_artists,
            ncols=2,
            height_ratios=np.ones(num_artists),
            left=left,
            right=right,
            bottom=bottom,
            top=top,
            hspace=hspace,
            wspace=wspace,
        )

        axes = np.empty((num_artists, 2), dtype=object)

        # Store information needed for the layout calculations.
        plot_info = {}

        for artist_idx, artist in artists_df.iterrows():

            artist_key = artist["artist_key"]
            artist_name = artist["Artist"]

            artist_songs_df = shared_artist_songs_df.loc[
                shared_artist_songs_df["artist_key"].eq(artist_key)
            ]

            songs_a = (
                artist_songs_df.loc[
                    artist_songs_df["playlist"].eq("playlist_a")
                ]
                .sort_values("song_order")
                .reset_index(drop=True)
            )

            songs_b = (
                artist_songs_df.loc[
                    artist_songs_df["playlist"].eq("playlist_b")
                ]
                .sort_values("song_order")
                .reset_index(drop=True)
            )

            # Use the same x-axis limit for both playlists.
            max_listens = artist_songs_df["listens"].max()

            x_max = max(
                1,
                float(max_listens) * 1.18,
            )

            for col_idx, (songs_df, playlist_name, color) in enumerate([
                (songs_a, self.pl_a_name, self.pl_a_color),
                (songs_b, self.pl_b_name, self.pl_b_color),
            ]):

                ax = fig.add_subplot(gs[artist_idx, col_idx])
                axes[artist_idx, col_idx] = ax

                ax.set_title(
                    f"{artist_name} — {playlist_name}",
                    fontsize=10,
                    pad=12,
                )

                ax.set_xlim(0, x_max)
                ax.set_yticks([])

                ax.xaxis.set_major_locator(
                    MaxNLocator(nbins=5, integer=True)
                )
                ax.xaxis.set_major_formatter(
                    StrMethodFormatter("{x:,.0f}")
                )

                ax.tick_params(
                    axis="x",
                    labelsize=8,
                    pad=4,
                )

                ax.set_axisbelow(True)

                if songs_df.empty:
                    ax.text(
                        0.5,
                        0.5,
                        "No songs found",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                    )

                    plot_info[(artist_idx, col_idx)] = {
                        "ax": ax,
                        "songs_df": songs_df,
                        "labels": [],
                        "color": color,
                        "x_max": x_max,
                        "total_height": 0,
                    }

                    continue

                # Create song labels above the bars.
                labels = []

                for song in songs_df.itertuples(index=False):

                    label = ax.text(
                        0.03,
                        0,
                        song.label,
                        transform=ax.get_yaxis_transform(),
                        ha="left",
                        va="bottom",
                        fontsize=8,
                    )

                    labels.append(label)

                plot_info[(artist_idx, col_idx)] = {
                    "ax": ax,
                    "songs_df": songs_df,
                    "labels": labels,
                    "color": color,
                    "x_max": x_max,
                    "total_height": 0,
                }

        # Draw the figure so text dimensions can be measured.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # Wrap labels to fit the available width of each chart.
        for info in plot_info.values():

            ax = info["ax"]

            if not info["labels"]:
                continue

            available_width = (
                ax.get_window_extent(renderer).width * 0.94
            )

            for label in info["labels"]:
                self.playlist_a._wrap_text_to_width(
                    label,
                    renderer,
                    available_width,
                )

        # Redraw after wrapping to obtain the actual text dimensions.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # Calculate vertical positions independently for each playlist.
        #
        # Vertical positions are measured in inches. The final axes
        # height will be made proportional to these values, allowing
        # label and bar spacing to remain consistent across charts.
        label_gap = 0.04
        bar_height = 0.10
        row_gap = 0.12
        top_padding = 0.04
        bottom_padding = 0.04

        for info in plot_info.values():

            if not info["labels"]:
                continue

            cursor = top_padding

            label_y_positions = []
            bar_y_positions = []

            for label in info["labels"]:

                # Convert the rendered label height from pixels to inches.
                label_height = (
                    label.get_window_extent(renderer).height / fig.dpi
                )

                # Position the label immediately above its bar.
                label_y = cursor + label_height

                bar_y = (
                    label_y
                    + label_gap
                    + bar_height / 2
                )

                label_y_positions.append(label_y)
                bar_y_positions.append(bar_y)

                cursor = (
                    bar_y
                    + bar_height / 2
                    + row_gap
                )

            info["label_y_positions"] = label_y_positions
            info["bar_y_positions"] = bar_y_positions

            info["total_height"] = cursor + bottom_padding

        # Determine the required height for each artist's pair of charts.
        artist_panel_heights = []

        for artist_idx in range(num_artists):

            artist_height = max(
                plot_info[(artist_idx, 0)]["total_height"],
                plot_info[(artist_idx, 1)]["total_height"],
                0.90,
            )

            artist_panel_heights.append(artist_height)

        # Both charts for an artist will use the same vertical scale.
        for artist_idx, panel_height in enumerate(artist_panel_heights):

            for col_idx in range(2):

                info = plot_info[(artist_idx, col_idx)]
                ax = info["ax"]

                ax.set_ylim(panel_height, 0)

        # Make each subplot's physical height proportional to its
        # required content height.
        gs.set_height_ratios(artist_panel_heights)

        # Account for subplot spacing when calculating figure height.
        vertical_space_fraction = top - bottom

        total_axes_height = sum(artist_panel_heights)

        figure_height = (
            total_axes_height
            * (1 + hspace * (num_artists - 1) / num_artists)
            / vertical_space_fraction
        )

        fig.set_size_inches(
            figure_width,
            figure_height,
            forward=True,
        )

        # Draw bars and position labels.
        for (artist_idx, col_idx), info in plot_info.items():

            ax = info["ax"]
            songs_df = info["songs_df"]

            if songs_df.empty:
                continue

            # Position each label independently above its corresponding bar.
            for label, y in zip(
                info["labels"],
                info["label_y_positions"],
            ):
                label.set_y(y)

            # Draw horizontal bars.
            bars = ax.barh(
                info["bar_y_positions"],
                songs_df["listens"],
                color=info["color"],
                alpha=0.8,
                height=bar_height,
                zorder=2,
            )

            # Display listen counts at the end of each bar.
            ax.bar_label(
                bars,
                labels=[
                    f"{value:,.0f}"
                    for value in songs_df["listens"]
                ],
                padding=5,
                fontsize=8,
            )

            # Only display the x-axis label on the bottom row.
            if artist_idx == num_artists - 1:
                ax.set_xlabel(
                    "Number of Listens",
                    labelpad=8,
                )

        # Overall figure title, with dedicated space above the first row.
        fig.suptitle(
            "Top Songs from Shared Artists",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )

        return fig, axes


    def _prepare_summary_statistics(self) -> dict:
        """
        Calculate summary statistics for both playlists and their overlap.

        Returns a dictionary containing three sections:
            - Playlist A
            - Shared
            - Playlist B
        """

        # Get the unique track and artist keys for each playlist.
        songs_a = set(self.playlist_a.songs_df["track_key"])
        songs_b = set(self.playlist_b.songs_df["track_key"])

        artists_a = set(self.playlist_a.song_artists_df["artist_key"].dropna())
        artists_b = set(self.playlist_b.song_artists_df["artist_key"].dropna())

        # Calculate the individual playlist statistics.
        playlist_a_stats = {
            "Songs": len(songs_a),
            "Artists": len(artists_a),
            "Total listens": self.playlist_a.songs_df["Number Listens"].sum(),
        }

        playlist_b_stats = {
            "Songs": len(songs_b),
            "Artists": len(artists_b),
            "Total listens": self.playlist_b.songs_df["Number Listens"].sum(),
        }

        # Calculate the shared statistics.
        shared_stats = {
            "Shared songs": len(songs_a & songs_b),
            "Shared artists": len(artists_a & artists_b),
            "Song Jaccard similarity": self._jaccard_similarity(
                songs_a, songs_b
            ),
            "Artist Jaccard similarity": self._jaccard_similarity(
                artists_a, artists_b
            ),
        }

        return {
            self.pl_a_name: playlist_a_stats,
            "Shared": shared_stats,
            self.pl_b_name: playlist_b_stats,
        }


    def _prepare_top_songs(self) -> dict:
        """
        Prepare the most-played songs for both playlists.

        Selects the configured number of top songs, retaining ties,
        and aggregates the contributing artist names.

        Returns:
            Dictionary containing the prepared DataFrames for
            Playlist A and Playlist B.
        """

        num_top_songs = self.cfg.num_top_songs_shared

        if (
            isinstance(num_top_songs, bool)
            or not isinstance(num_top_songs, (int, np.integer))
            or num_top_songs < 1
        ):
            raise ValueError("num_top_songs must be a positive integer.")

        prepared = {}

        for key, playlist in [
            ("playlist_a", self.playlist_a),
            ("playlist_b", self.playlist_b),
        ]:

            # Select the top N songs, retaining ties.
            topn_df = (
                playlist.songs_df
                .nlargest(
                    num_top_songs,
                    "Number Listens",
                    keep="all",
                )
                .copy()
            )

            # Add all contributing artist names.
            artist_labels_df = playlist._prepare_song_artist_labels()

            topn_df = topn_df.merge(
                artist_labels_df,
                on="track_key",
                how="left",
                validate="one_to_one",
            )

            topn_df["Artists"] = topn_df["Artists"].fillna("")

            # Construct the display label.
            topn_df["label"] = (
                topn_df["Song"].astype(str)
                + " - "
                + topn_df["Artists"]
            )

            # Sort ascending because barh places the last row at the top.
            plot_df = topn_df.sort_values(
                ["Number Listens", "rank"],
                ascending=[True, False],
                kind="stable",
            ).reset_index(drop=True)

            prepared[key] = plot_df

        return prepared


    def _prepare_top_artists(self) -> dict:
        """
        Prepare the top artists for both playlists.

        Artists are ranked independently by:
            - Total attributed listens
            - Number of distinct tracks

        Returns:
            Dictionary containing the prepared artist DataFrames
            for each playlist and ranking metric.
        """

        num_top_artists = self.cfg.num_top_artists_shared

        if (
            isinstance(num_top_artists, bool)
            or not isinstance(num_top_artists, (int, np.integer))
            or num_top_artists < 1
        ):
            raise ValueError("num_top_artists must be a positive integer.")

        prepared = {}

        for playlist_key, playlist in [
            ("playlist_a", self.playlist_a),
            ("playlist_b", self.playlist_b),
        ]:

            # Retrieve the artist metrics.
            artist_metrics_df = playlist._prepare_artist_metrics()

            prepared[playlist_key] = {}

            # Prepare the top artists using both ranking methods.
            for metric in ["total_listens", "track_count"]:

                plot_df = (
                    artist_metrics_df
                    .sort_values(
                        [metric, "Artist"],
                        ascending=[False, True],
                        kind="stable",
                    )
                    .head(num_top_artists)
                    .reset_index(drop=True)
                )

                prepared[playlist_key][metric] = plot_df

        return prepared

    
    def _prepare_shared_songs(self) -> pd.DataFrame:
        """
        Prepare data for comparing shared songs.

        Returns one row per shared song, containing:
            - track_key
            - Song
            - Artists
            - rank_a
            - rank_b
            - listens_a
            - listens_b

        Songs are sorted by their average ranking across both playlists.
        If the number of shared songs exceeds max_shared_songs,
        only the most prominent shared songs are retained.
        """

        # Select the relevant columns from each playlist.
        songs_a = (
            self.playlist_a.songs_df[
                ["track_key", "Song", "rank", "Number Listens"]
            ]
            .rename(
                columns={
                    "rank": "rank_a",
                    "Number Listens": "listens_a",
                }
            )
        )

        songs_b = (
            self.playlist_b.songs_df[
                ["track_key", "rank", "Number Listens"]
            ]
            .rename(
                columns={
                    "rank": "rank_b",
                    "Number Listens": "listens_b",
                }
            )
        )

        # Find songs present in both playlists.
        shared_songs_df = songs_a.merge(
            songs_b,
            on="track_key",
            how="inner",
            validate="one_to_one",
        )

        # Add the contributing artist names for display.
        artist_labels_df = self.playlist_a._prepare_song_artist_labels()

        shared_songs_df = shared_songs_df.merge(
            artist_labels_df,
            on="track_key",
            how="left",
            validate="one_to_one",
        )

        # Calculate average ranking across the two playlists.
        shared_songs_df["average_rank"] = shared_songs_df[
            ["rank_a", "rank_b"]
        ].mean(axis=1)

        # Sort by average ranking, using the best individual rank as
        # a secondary sort key.
        shared_songs_df = shared_songs_df.sort_values(
            ["average_rank", "rank_a", "rank_b"],
            ascending=True,
            kind="stable",
        )

        # Apply the configured maximum.
        max_shared_songs = self.cfg.max_shared_songs

        if (
            isinstance(max_shared_songs, bool)
            or not isinstance(max_shared_songs, (int, np.integer))
            or max_shared_songs < 1
        ):
            raise ValueError(
                "max_shared_songs must be a positive integer."
            )

        shared_songs_df = shared_songs_df.head(max_shared_songs)

        # Create labels for the plot.
        shared_songs_df["label"] = (
            shared_songs_df["Song"].astype(str)
            + " — "
            + shared_songs_df["Artists"].fillna("")
        )

        return shared_songs_df[
            [
                "track_key",
                "Song",
                "Artists",
                "label",
                "rank_a",
                "rank_b",
                "listens_a",
                "listens_b",
            ]
        ].reset_index(drop=True)


    def _prepare_shared_artists(self) -> pd.DataFrame:
        """
        Prepare data for comparing shared artists.

        Returns one row per shared artist, containing:
            - artist_key
            - Artist
            - track_count_a / track_count_b
            - total_listens_a / total_listens_b
        """

        # Retrieve artist metrics for each playlist.
        artist_metrics_a = self.playlist_a._prepare_artist_metrics()
        artist_metrics_b = self.playlist_b._prepare_artist_metrics()

        # Select and rename the relevant columns.
        artist_metrics_a = artist_metrics_a[
            ["artist_key", "Artist", "track_count", "total_listens"]
        ].rename(
            columns={
                "track_count": "track_count_a",
                "total_listens": "total_listens_a",
            }
        )

        artist_metrics_b = artist_metrics_b[
            ["artist_key", "track_count", "total_listens"]
        ].rename(
            columns={
                "track_count": "track_count_b",
                "total_listens": "total_listens_b",
            }
        )

        # Find artists appearing in both playlists.
        shared_artists_df = artist_metrics_a.merge(
            artist_metrics_b,
            on="artist_key",
            how="inner",
            validate="one_to_one",
        )

        return (
            shared_artists_df
            .sort_values("Artist")
            .reset_index(drop=True)
        )

    
    def _prepare_listening_dist(self) -> dict:
        """
        Prepare listen-count distributions for both playlists.

        Calculates shared histogram bin boundaries using the combined
        listen counts from both playlists.

        Returns:
            Dictionary containing:
                - listens_a
                - listens_b
                - bin_edges
        """

        listens_a = (
            pd.to_numeric(
                self.playlist_a.songs_df["Number Listens"],
                errors="coerce",
            )
            .dropna()
            .to_numpy(dtype=float)
        )

        listens_b = (
            pd.to_numeric(
                self.playlist_b.songs_df["Number Listens"],
                errors="coerce",
            )
            .dropna()
            .to_numpy(dtype=float)
        )

        # Remove any non-finite values.
        listens_a = listens_a[np.isfinite(listens_a)]
        listens_b = listens_b[np.isfinite(listens_b)]

        # Calculate common bin boundaries using both distributions.
        combined_listens = np.concatenate([listens_a, listens_b])

        if combined_listens.size:
            bin_edges = np.histogram_bin_edges(
                combined_listens,
                bins="fd",
            )
        else:
            bin_edges = np.array([])

        return {
            "listens_a": listens_a,
            "listens_b": listens_b,
            "bin_edges": bin_edges,
        }


    def _prepare_song_listening_conc(self) -> dict:
        """
        Prepare cumulative listening concentration data for both playlists.

        Returns:
            Dictionary containing the prepared concentration DataFrames
            for Playlist A and Playlist B.
        """

        concentration_a = (
            self.playlist_a._prepare_listening_concentration()
        )

        concentration_b = (
            self.playlist_b._prepare_listening_concentration()
        )

        return {
            "playlist_a": concentration_a,
            "playlist_b": concentration_b,
        }


    def _prepare_artist_listening_conc(self) -> dict:
        """
        Prepare cumulative artist listening concentration data
        for both playlists.
        """

        concentration_a = (
            self.playlist_a._prepare_artist_listening_concentration()
        )

        concentration_b = (
            self.playlist_b._prepare_artist_listening_concentration()
        )

        return {
            "playlist_a": concentration_a,
            "playlist_b": concentration_b,
        }


    def _prepare_shared_artist_songs(self) -> pd.DataFrame:
        """
        Prepare the top songs for the most prominent shared artists.

        Shared artists are selected using the geometric mean of their
        total attributed listens across both playlists.

        For each selected artist, returns up to the configured number
        of most-played songs from each playlist.

        Returns one row per selected artist/song/playlist combination,
        containing:
            - artist_order
            - artist_key
            - Artist
            - prominence_score
            - playlist
            - song_order
            - track_key
            - rank
            - Song
            - Artists
            - label
            - listens
        """

        max_artists = self.cfg.max_shared_artists_w_songs
        max_songs = self.cfg.max_songs_per_shared_artist

        # Validate configuration values.
        for name, value in [
            ("max_shared_artists_w_songs", max_artists),
            ("max_songs_per_shared_artist", max_songs),
        ]:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")

        # Retrieve artist metrics for each playlist.
        artist_metrics_a = self.playlist_a._prepare_artist_metrics()
        artist_metrics_b = self.playlist_b._prepare_artist_metrics()

        # Select the relevant columns and find shared artists.
        shared_artists_df = (
            artist_metrics_a[
                ["artist_key", "Artist", "total_listens"]
            ]
            .rename(
                columns={"total_listens": "total_listens_a"}
            )
            .merge(
                artist_metrics_b[
                    ["artist_key", "total_listens"]
                ].rename(
                    columns={"total_listens": "total_listens_b"}
                ),
                on="artist_key",
                how="inner",
                validate="one_to_one",
            )
        )

        # Calculate geometric-mean prominence.
        shared_artists_df["prominence_score"] = (
            np.sqrt(shared_artists_df["total_listens_a"])
            * np.sqrt(shared_artists_df["total_listens_b"])
        )

        # Select the most prominent shared artists.
        shared_artists_df = (
            shared_artists_df
            .sort_values(
                ["prominence_score", "Artist"],
                ascending=[False, True],
                kind="stable",
            )
            .head(max_artists)
            .reset_index(drop=True)
        )

        output_columns = [
            "artist_order",
            "artist_key",
            "Artist",
            "prominence_score",
            "playlist",
            "song_order",
            "track_key",
            "rank",
            "Song",
            "Artists",
            "label",
            "listens",
        ]

        if shared_artists_df.empty:
            return pd.DataFrame(columns=output_columns)

        # Prepare the contributing-artist labels for every track.
        artist_labels_a = self.playlist_a._prepare_song_artist_labels()
        artist_labels_b = self.playlist_b._prepare_song_artist_labels()

        playlists = [
            ("playlist_a", self.playlist_a, artist_labels_a),
            ("playlist_b", self.playlist_b, artist_labels_b),
        ]

        records = []

        # Retrieve the top songs for each selected artist.
        for artist_order, artist in shared_artists_df.iterrows():

            artist_key = artist["artist_key"]

            for playlist_name, playlist, artist_labels in playlists:

                # Get tracks featuring this artist.
                songs_df = (
                    playlist.artist_df.loc[
                        playlist.artist_df["artist_key"].eq(artist_key),
                        ["track_key", "rank", "Song", "Number Listens"],
                    ]
                    .drop_duplicates(subset="track_key")
                    .rename(
                        columns={"Number Listens": "listens"}
                    )
                )

                # Add all contributing artist names to each song.
                songs_df = songs_df.merge(
                    artist_labels,
                    on="track_key",
                    how="left",
                    validate="one_to_one",
                )

                songs_df["Artists"] = songs_df["Artists"].fillna("")

                # Construct labels containing the song and all its artists.
                songs_df["label"] = (
                    songs_df["Song"].astype(str)
                    + " — "
                    + songs_df["Artists"].astype(str)
                )

                # If artist labels are unavailable, use the song title alone.
                missing_artists = songs_df["Artists"].eq("")

                songs_df.loc[missing_artists, "label"] = (
                    songs_df.loc[missing_artists, "Song"].astype(str)
                )

                # Select the most-played songs, breaking ties by playlist rank.
                songs_df = (
                    songs_df
                    .sort_values(
                        ["listens", "rank"],
                        ascending=[False, True],
                        kind="stable",
                    )
                    .head(max_songs)
                    .reset_index(drop=True)
                )

                for song_order, song in enumerate(songs_df.itertuples(index=False)):

                    records.append({
                        "artist_order": artist_order,
                        "artist_key": artist_key,
                        "Artist": artist["Artist"],
                        "prominence_score": artist["prominence_score"],
                        "playlist": playlist_name,
                        "song_order": song_order,
                        "track_key": song.track_key,
                        "rank": song.rank,
                        "Song": song.Song,
                        "Artists": song.Artists,
                        "label": song.label,
                        "listens": song.listens,
                    })

        return pd.DataFrame(records, columns=output_columns)


    @staticmethod
    def _jaccard_similarity(set_a: set, set_b: set) -> float | None:
        """
        Calculate the Jaccard similarity between two sets.

        Returns None if both sets are empty.
        """
        union = set_a | set_b

        if not union:
            return None

        return len(set_a & set_b) / len(union)


    def make_pdf_report(self, outfile_name: Path):
        """
        Convenience function to call all the Class's metric* functions and
        write a PDF report containing the plots returned by each.

        Parameters
            outfile_name (Path): Path to file where PDF will be written
        """
        with PdfPages(outfile_name) as pdf:
            if self.cfg.shared_summary_stats:
                fig, axes = self.metric_summary_statistics()
                self._save_figure(pdf, fig)
            if self.cfg.shared_top_songs:
                fig, axes = self.metric_top_songs()
                self._save_figure(pdf, fig)
            if self.cfg.shared_top_artists:
                fig, axes = self.metric_top_artists()
                self._save_figure(pdf, fig)
            if self.cfg.shared_songs:
                fig, axes = self.metric_shared_songs()
                self._save_figure(pdf, fig)
            if self.cfg.shared_artists:
                fig, axes = self.metric_shared_artists()
                self._save_figure(pdf, fig)
            if self.cfg.shared_listening_dist:
                fig, axes = self.metric_listening_dist()
                self._save_figure(pdf, fig)
            if self.cfg.shared_song_listening_conc:
                fig, axes = self.metric_song_listening_conc()
                self._save_figure(pdf, fig)
            if self.cfg.shared_artist_listening_conc:
                fig, axes = self.metric_artist_listening_conc()
                self._save_figure(pdf, fig)
            if self.cfg.shared_artists_w_songs:
                fig, axes = self.metric_shared_artist_songs()
                self._save_figure(pdf, fig)
        

        return


    @staticmethod
    def _save_figure(pdf, fig):
        if fig is None:
            return

        try:
            pdf.savefig(fig, bbox_inches="tight")
        finally:
            plt.close(fig)