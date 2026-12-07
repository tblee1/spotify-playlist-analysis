import pandas as pd
import numpy as np
import textwrap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from pathlib import Path
import re
from .Config import Config
from hashlib import sha256
import json
from unicodedata import normalize

REQUIRED_COLS = ["Song", "Artist", "Number Listens"]

class PlaylistHelper:
    """
    The PlaylistHelper class contains functionality to analyze a playlist
    using pandas and matplotlib. The playlist must be stored in csv format
    with at least the following columns listed in the header:
        - Song: Track title
        - Artist: Comma separated list of contributing artists. The first
                  artist is assumed to be the primary artist.
        - Number Listens: Number of times the track was played.

    Each track receives a deterministic track_key based on its
    normalized title and contributing artists. This key is used
    to identify and match tracks across playlists.

    Artist names are normalized into artist_key values for
    consistent grouping and matching. The original spelling
    of the first encountered name is retained for display.

    Assumptions and limitations:
        - Artist names cannot contain commas.
        - Track fingerprints must be unique within a playlist.
        - Artist names cannot be reliably distinguished if two
          different artists have the same normalized name.
    """

    def __init__(self, filename:Path, cfg:Config):
        #
        # Class members, listed here for clarity.
        #

        # Configuration for metrics reporting.
        self.cfg: Config = cfg

        # DataFrame to hold the songs: one row per song (i.e., one
        # row per playlist entry).
        self.songs_df: pd.DataFrame = None

        # DataFrame to link songs to each contributing artist: one row
        # per song/artist pair.
        self.song_artists_df: pd.DataFrame = None

        # Combination of the two dataframes above for convenient artist level
        # analysis. Each artist appears N times: once per featuring artist.
        self.artist_df: pd.DataFrame = None

        #
        # Read the csv into a dataframe.
        # We won't store this dataframe in the class - it's just for 
        # convenience in this function.
        # All required columns must be populated for each entry.
        #
        playlist_df = pd.read_csv(
            filename,
            usecols=REQUIRED_COLS,
            converters={"Artist": self._parse_artists}
        )
        playlist_df = playlist_df.dropna(
            subset=REQUIRED_COLS
        ).copy()
        # Ensure listen counts are numeric.
        playlist_df["Number Listens"] = pd.to_numeric(
            playlist_df["Number Listens"],
            errors="raise",
        )
        # Listen counts should not be negative.
        if (playlist_df["Number Listens"].dropna() < 0).any():
            raise ValueError("Number Listens cannot be negative.")

        # Add a song rank column.
        playlist_df = playlist_df\
            .sort_values(by="Number Listens", ascending=False)
        playlist_df.insert(1, "rank", range(1, len(playlist_df) + 1))

        #
        # Add a column to identify a specific track using a lookup key.
        #

        # Deterministic identifier for matching recordings across playlists.
        # (A track "fingerprint")
        playlist_df["track_key"] = [
            self._make_track_key(song, artists)
            for song, artists in zip(
                playlist_df["Song"],
                playlist_df["Artist"],
            )
        ]

        # Ensure every playlist entry has a valid track key.
        if playlist_df["track_key"].isna().any():
            raise ValueError(
                "Unable to generate track_key for one or more tracks."
            )

        # Ensure track_key uniquely identifies each playlist entry.
        if playlist_df["track_key"].duplicated().any():
            raise ValueError(
                "Duplicate track_key values detected. "
                "The track fingerprints cannot uniquely identify "
                "all playlist entries."
            )

        #
        # Create the DataFrames for storage in the class.
        #

        self.songs_df = playlist_df[
            ["track_key", "rank", "Song", "Number Listens"]
        ].copy()

        self.song_artists_df = playlist_df[["track_key", "Artist"]]\
            .explode("Artist", ignore_index=True)\
            .dropna(subset=["Artist"])\
            .copy()
        # Normalized artist identifier for cross-playlist matching.
        self.song_artists_df["artist_key"] = self.song_artists_df["Artist"]\
            .map(self._normalize_text)\
        # Remove duplicate song/artist relationships.
        self.song_artists_df = self.song_artists_df.drop_duplicates(
            subset=["track_key", "artist_key"]
        )
        # Create a mapping from normalized artist keys to the first
        # original artist name encountered in the playlist.
        artist_display_names = self.song_artists_df\
            .drop_duplicates("artist_key")\
            .set_index("artist_key")["Artist"]
        # Replace individual artist names with their canonical display names.
        self.song_artists_df["Artist"] = self.song_artists_df["artist_key"]\
            .map(artist_display_names)

        self.artist_df = self.song_artists_df.merge(
            self.songs_df,
            on="track_key",
            how="left",
            validate="many_to_one",
        )

        return


    @staticmethod
    def _normalize_text(value):
        """
        Normalize text for generating consistent identity keys.

        - Normalize Unicode.
        - Remove leading/trailing whitespace.
        - Collapse consecutive whitespace.
        - Ignore capitalization.
        """

        if value is None or pd.isna(value):
            return ""

        value = normalize("NFKC", str(value))

        return " ".join(value.split()).casefold()


    @classmethod
    def _make_track_key(cls, song, artists):
        """
        Generate a deterministic identifier for a song.

        The key is based on the song title and all contributing artists.
        Artist ordering does not affect the resulting key.
        """
        normalized_song = cls._normalize_text(song)

        normalized_artists = sorted({
            cls._normalize_text(artist)
            for artist in artists if cls._normalize_text(artist)
        })

        # Don't generate potentially misleading identifiers for
        # incomplete song metadata.
        if not normalized_song or not normalized_artists:
            return pd.NA

        # Serialize the components unambiguously before hashing.
        identity = json.dumps(
            [normalized_song, normalized_artists],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return sha256(
            identity.encode("utf-8")
        ).hexdigest()


    @staticmethod
    def _parse_artists(value):
        """
        Split the artist column into a list of contributing artists.
        """
        if value is None or pd.isna(value) or not str(value).strip():
            return []

        return [
            artist.strip()
            for artist in re.split(r",\s*", str(value))
            if artist.strip()
        ]


    def metric_most_played_songs(self):
        """
        Report the most played songs, and the distribution over the number of
        listens.

        Returns
            (tuple) Figure, axis1, axis2
        """
        # Aggregate artists so we can report song titles with all contributing
        # artists.
        agg_artists_df = self._prepare_song_artist_labels()

        # Get the top N songs (may have more than N if there are ties).
        topn_df = self.songs_df\
            .nlargest(
                self.cfg.num_top_songs,
                "Number Listens",
                keep='all'
            )\
            .merge(
                agg_artists_df,
                on="track_key",
                how="left",
                validate="one_to_one"
            )

        # matplotlib puts that first value in the df on the bottom, but we
        # want the largest on top, so reverse sort to create the dataframe
        # that we want to plot.
        plot_df = topn_df.sort_values("Number Listens", ascending=True)

        #
        # Create the figure and axes
        #

        # ax1 will plot a horizontal bar chart with the top N songs.
        # ax2 will plot a histogram displaying the distribution over number of
        # listens.
        fig, (ax1, ax2) = plt.subplots(
            nrows=1,
            ncols=2,
            figsize=(8, 4),
            #gridspec_kw={"width_ratios": [1.25, 1.0]},
        )

        #
        # Horizontal bar char
        #

        ax1.set_title(f"Top {self.cfg.num_top_songs} Most-Played Songs")
        ax1.set_xlabel("Number of listens")
        ax1.tick_params(axis="y", left=False, labelleft=False) # hide ticks
        y_positions = range(len(plot_df))
        bars = ax1.barh(
            y_positions,
            plot_df["Number Listens"],
            color=self.cfg.top_songs_bar_color
        )        

        # Set the horizontal limits before positioning text. This allows
        # us to calculate the actual available pixel width inside each bar.
        ax1.set_xlim(0, plot_df["Number Listens"].max() * 1.12)

        # Put song title and artist inside bars instead of on the axis.
        label_x = 2 # Position of the song labels inside each bar (padding).
        text_objects = [] # references to text objects so we can adjust later.
        for bar, song, artists in zip(
            bars,
            plot_df["Song"],
            plot_df["Artists"],
        ):
            label_text = f"{song} - {artists}"
            text_obj = ax1.text(
                label_x,
                bar.get_y() + bar.get_height() / 2,
                label_text,
                va="center",
                ha="left",
                color=self.cfg.top_songs_bar_txt_color,
                fontsize=9
            )
            text_objects.append((bar, text_obj, label_text))

        # Display the listen count at the end of each bar.
        ax1.bar_label(bars, fmt="%d", padding=4)

        # Improve readability.
        ax1.set_axisbelow(True)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        #
        # Histogram for listening distribution
        #

        listens_df = self.songs_df["Number Listens"].dropna()
        ax2.hist(
            listens_df,
            bins="auto", # TODO make configurable - recommend fd
            edgecolor="black",
            alpha=0.8,
            color=self.cfg.top_songs_hist_color
        )
        ax2.set_title("Distribution of Listens per Track")
        ax2.set_xlabel("Number of Listens")
        ax2.set_ylabel("Number of Songs")
        ax2.set_axisbelow(True)

        #
        # Go back through the bars and wrap song labels if too long. If
        # wrapping increased the height of the label, then adjust the height
        # of the figure until all labels fit in their bars.
        #

        max_iterations = 10
        converged = False
        for _ in range(max_iterations):
            # Render the current figure so we can measure actual dimensions.
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            required_scale = 1.0
            for bar, text_obj, original_text in text_objects:
                # Restore the original, unwrapped text.
                # This allows labels to use additional width after resizing.
                text_obj.set_text(original_text)

                y = bar.get_y() + bar.get_height() / 2

                # Determine the available width in pixels, from the
                # beginning of the label to the end of its bar.
                x_start = ax1.transData.transform((label_x, y))[0]
                x_end = ax1.transData.transform((bar.get_width(), y))[0]

                # Leave a small gap between the label and the bar endpoint.
                available_width = max(1, x_end - x_start - 4)

                # Wrap the label to fit its available horizontal space.
                self._wrap_text_to_width(text_obj, renderer, available_width)

                # Measure the actual rendered heights of the bar and text.
                bar_height = bar.get_window_extent(renderer).height
                text_height = text_obj.get_window_extent(renderer).height

                # Determine how much larger the figure needs to be vertically
                # for this particular label to fit.
                required_scale = max(
                    required_scale,
                    (text_height + 6) / bar_height
                )

            # If every label fits, no further resizing is necessary.
            if required_scale <= 1.0:
                converged = True
                break

            # Increase both dimensions proportionally.
            fig_width, fig_height = fig.get_size_inches()
            scale = required_scale * 1.05

            fig.set_size_inches(
                fig_width * scale,
                fig_height * scale,
                forward=True
            )

            # Recalculate the subplot positions after resizing.
            # The next iteration will then rewrap the labels.
            fig.tight_layout()

        if not converged:
            raise RuntimeError(
                f"Text layout did not converge after {max_iterations} "\
                f"iterations."
            )

        # Perform a final render using the completed layout.
        fig.canvas.draw()

        return fig, ax1, ax2


    def metric_fav_songs_per_artist(self):
        """
        Report the most played tracks featuring top artists. In this metric,
        top artists are those who appear the most frequently in the playlist,
        either as the primary artist, or a featured artist.

        Returns
            (tuple) Figure, axis

        TODO: Make sure no error if there aren't enough songs or artists
        """
        # Data preparation step: aggregate artists so we can report song titles
        # with all contributing artists.
        agg_artists_df = self._prepare_song_artist_labels()

        #
        # Get top N artists by number of features
        #
        artist_metrics_df = self._prepare_artist_metrics()
        top_artist_keys_list = artist_metrics_df\
            .sort_values(
                ["track_count", "Artist"],
                ascending=[False, True],
            )\
            .head(self.cfg.top_songs_from_artists_num_artists)["artist_key"]\
            .tolist()
        artist_order = {
            artist: i for i, artist in enumerate(top_artist_keys_list)
        }

        # Create a mapping between normalized identifiers and display names.
        artist_names_df = artist_metrics_df.set_index("artist_key")["Artist"]

        # Select the most-played songs for each top artist.
        plot_df = self.artist_df[
                self.artist_df["artist_key"].isin(top_artist_keys_list)
            ]\
            .assign(
                _artist_order=lambda df: df["artist_key"].map(artist_order)
            )\
            .sort_values(
                ["_artist_order", "Number Listens", "rank"],
                ascending=[True, False, True],
            )\
            .groupby("artist_key", sort=False)\
            .head(self.cfg.top_songs_from_artists_num_songs)\
            .drop(columns="_artist_order")\
            .reset_index(drop=True)\
            .merge(
                agg_artists_df,
                on="track_key",
                how="left",
                validate="many_to_one",
            )

        #
        # Assign y-coordinates, leaving a gap between artist groups.
        #
        plot_df["y"] = 0.0
        artist_centers = {}
        separators = []
        next_y = 0
        group_gap = 1
        for i, artist_key in enumerate(top_artist_keys_list):
            idx = plot_df.index[
                plot_df["artist_key"] == artist_key
            ]
            y_positions = list(range(next_y, next_y + len(idx)))
            plot_df.loc[idx, "y"] = y_positions
            artist_centers[artist_key] = sum(y_positions) / len(idx)
            next_y += len(idx)
            if i < len(top_artist_keys_list) - 1:
                separators.append(next_y)
                next_y += group_gap

        #
        # Create the figure and axes
        #
        fig = plt.figure(figsize=(10, 6))
        gs = fig.add_gridspec(
            1, 2,
            width_ratios=[1.4, 6.8],
            wspace=0.02
        )
        ax = fig.add_subplot(gs[0, 1])
        artist_ax = fig.add_subplot(gs[0, 0], sharey=ax)
        ax.set_ylim(plot_df["y"].max() + 0.6, -0.6) # so first artist apppears
                                                    # at top

        #
        # Artist labels on left-most axis
        #
        artist_ax.set_xlim(0, 1)
        artist_ax.tick_params(
            axis="both",
            which="both",
            left=False,
            labelleft=False,
            bottom=False,
            labelbottom=False,
        )
        for spine in artist_ax.spines.values():
            spine.set_visible(False)

        # Assign a color to each artist.
        artist_colors = {
            artist_key: f"C{i}"
            for i, artist_key in enumerate(top_artist_keys_list)
        }

        # Display artist names centered next to their respective groups.
        for artist_key, center in artist_centers.items():
            artist_ax.text(
                0.98,
                center,
                artist_names_df.loc[artist_key],
                transform=artist_ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontweight="bold",
                color=artist_colors[artist_key],
            )

        #
        # Draw the horizontal stem plots
        #
        for i, artist_key in enumerate(top_artist_keys_list):
            group = plot_df[plot_df["artist_key"] == artist_key]
            stem = ax.stem(
                group["y"],
                group["Number Listens"],
                orientation="horizontal",
                linefmt=f"C{i}-",
                markerfmt=f"C{i}o",
                basefmt=" ",
            )
            stem.markerline.set_markersize(8)
            stem.stemlines.set_linewidth(1.5)

        for _, row in plot_df.iterrows():
            # Add song titles and featured artists above each stem.
            ax.annotate(
                f'{row["Song"]} - {row["Artists"]}',
                xy=(0, row["y"]),
                xytext=(2, 3),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=9,
            )

            # Add the listen count just beyond the marker.
            ax.annotate(
                f'{int(row["Number Listens"]):,}',
                xy=(row["Number Listens"], row["y"]),
                xytext=(6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9,
            )

        #
        # Add separators between artists
        #
        for y in separators:
            for separator_ax in (artist_ax, ax):
                separator_ax.axhline(
                    y,
                    color="0.85",
                    linewidth=0.8,
                    zorder=0,
                )

        #
        # Configure the main plot
        #
        ax.set_xlim(0, plot_df["Number Listens"].max() * 1.15)
        ax.set_xlabel("Number of listens")
        ax.set_title("Most-Played Tracks From Top Artists", pad=15)
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        fig.subplots_adjust(
            left=0.04,
            right=0.98,
            top=0.85,
            bottom=0.15,
        )

        return fig, ax


    def metric_top_artists(self):
        """
        Report the top artists ranked by two different measures:
            1. Number of listens to tracks featuring the artist.
            2. Number of tracks featuring the artist.

        This method returns a figure with four axes:
            1. Top left: top N artists ranked by total listens
            2. Top right: distribution on artist popularity by total listens
            3. Bottom left: top N artists ranked by number of tracks
            4. Bottom right: distribution on artist popularity by number of 
                             tracks

        Collaborative tracks receive full listen credit for every credited
        artist.

        Returns
            (tuple) Figure, axis1, axis2, axis3, axis4
        """
        #
        # Prepare the data.
        #

        artist_metrics_df = self._prepare_artist_metrics()

        # Top artists by total listens.
        artist_listens_df = artist_metrics_df
        top_by_listens_df = artist_listens_df.head(
            self.cfg.num_top_artists
        )

        # Top artists by number of distinct tracks.
        artist_track_counts_df = artist_metrics_df\
            .sort_values(
                ["track_count", "Artist"],
                ascending=[False, True],
            )\
            .reset_index(drop=True)
        top_by_tracks_df = artist_track_counts_df.head(
            self.cfg.num_top_artists
        )

        # Distribution of artists by number of tracks.
        artists_per_track_count_df = (
            artist_metrics_df["track_count"]
            .value_counts()
            .sort_index()
        )

        #
        # Create the figure and axes.
        #
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(
            "Top Artists",
            fontsize=16,
            fontweight="bold",
        )

        #
        # Top left: top N artists by total listens
        #
        ax1 = axes[0, 0]
        x = range(len(top_by_listens_df))
        bars = ax1.bar(
            x,
            top_by_listens_df["total_listens"],
            color=self.cfg.top_artists_color
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(
            top_by_listens_df["Artist"],
            rotation=35,
            ha="right"
        )
        ax1.set_title(
            f"Top {self.cfg.num_top_artists} Artists by Total Listens"
        )
        ax1.set_ylabel("Total listens")
        ax1.bar_label(
            bars,
            labels=[
                f"{int(v):,}"
                for v in top_by_listens_df["total_listens"]
            ],
            padding=3,
        )

        #
        # Top right: distribution on artists by total listens
        #
        ax2 = axes[0, 1]
        ax2.hist(
            artist_listens_df["total_listens"],
            bins="auto",
            edgecolor="black",
            alpha=0.8,
            color=self.cfg.top_artists_dist_color
        )
        ax2.set_title("Distribution of Listens per Artist")
        ax2.set_xlabel("Total Listens")
        ax2.set_ylabel("Number of Artists")

        #
        # Bottom left: Top N artists by number of tracks
        #
        ax3 = axes[1, 0]
        x = range(len(top_by_tracks_df))
        bars = ax3.bar(
            x,
            top_by_tracks_df["track_count"],
            color=self.cfg.top_artists_color
        )
        ax3.set_xticks(x)
        ax3.set_xticklabels(
            top_by_tracks_df["Artist"],
            rotation=35,
            ha="right",
        )
        ax3.set_title(
            f"Top {self.cfg.num_top_artists} Artists by Number of Tracks"
        )
        ax3.set_ylabel("Number of Tracks")
        ax3.bar_label(
            bars,
            labels=[
                str(int(v))
                for v in top_by_tracks_df["track_count"]
            ],
            padding=3,
        )

        #
        # Bottom right: Distribution of tracks per artist
        #
        ax4 = axes[1, 1]
        x = artists_per_track_count_df.index.to_numpy()
        bars = ax4.bar(
            x,
            artists_per_track_count_df.values,
            width=0.8,
            color=self.cfg.top_artists_dist_color
        )
        ax4.set_xticks(x)
        ax4.set_xticklabels(x)
        ax4.set_title("Distribution of Tracks per Artist")
        ax4.set_xlabel("Number of Tracks")
        ax4.set_ylabel("Number of Artists")
        ax4.bar_label(
            bars,
            labels=[
                str(int(v)) if v > 0 else ""
                for v in artists_per_track_count_df.values
            ],
            padding=3,
        )

        #
        # Consistent formatting
        #
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.tight_layout(rect=[0, 0, 1, 0.96])

        return fig, ax1, ax2, ax3, ax4


    def metric_wildcards(self, num_wildcards:int, seed:int):
        """
        Report wildcards. A song is eligible if its primary artist appears on 
        exactly one distinct track in the playlist. This method attempts to
        represent wildcards spaced throughout the playlist.

        Parameters
            num_wildcards (int): The number of wildcard songs to return.
            seed (int): RNG seed.

        Returns
            (tuple) Figure, axis

        Raises
            ValueError: If there are no eligible wildcard songs.
        """
        #
        # Select wildcard songs
        #
        wildcards_df, num_wildcards = self._prepare_wildcards(
            num_wildcards=num_wildcards,
            seed=seed,
        )

        if len(wildcards_df) == 0:
            return None, None

        #
        # Configure the overall figure layout
        #

        fig_width = 12.5
        card_width = 0.45 # percent of the fig_width

        card_height = 2.15
        vertical_gap = 0.42

        top_margin = 0.70
        bottom_margin = 0.35

        # Calculate figure height based on number of cards.
        fig_height = top_margin\
            + num_wildcards * card_height\
            + (num_wildcards - 1) * vertical_gap\
            + bottom_margin

        fig = plt.figure(
            figsize=(fig_width, fig_height),
            facecolor="#FAFAFA",
        )

        fig.suptitle(
            "Wildcard Songs",
            fontsize=18,
            fontweight="bold",
            y=1 - 0.22 / fig_height,
        )

        # Use a different color for each card.
        cmap = plt.get_cmap("tab10")

        card_axes = []

        #
        # Create each card
        #

        for i, row in wildcards_df.iterrows():

            # Alternate between left and right positions.
            left_margin = 0.03
            right_margin = 0.03
            x = left_margin if i % 2 == 0 else 1 - card_width - right_margin

            # Calculate vertical position in inches, starting at the top.
            y_in = fig_height\
                - top_margin\
                - card_height\
                - i * (card_height + vertical_gap)\

            # Convert vertical position to figure coordinates.
            y = y_in / fig_height
            height = card_height / fig_height

            # Create an axes for the card.
            card_ax = fig.add_axes(
                [x, y, card_width, height]
            )

            card_ax.set_axis_off()

            card_axes.append(card_ax)

            #
            # Configure the card's color scheme
            #

            rgb = np.array(cmap(i % cmap.N)[:3])

            # Light background with a coordinating darker accent.
            face_color = tuple(0.92 + 0.08 * rgb)
            accent_color = tuple(0.72 * rgb)

            text_color = "#292929"
            muted_color = "#666666"

            # Draw the rounded card background.
            card_ax.add_patch(
                FancyBboxPatch(
                    (0.01, 0.03),
                    0.98,
                    0.94,
                    boxstyle="round,pad=0.012",
                    transform=card_ax.transAxes,
                    facecolor=face_color,
                    edgecolor=accent_color,
                    linewidth=1.6,
                )
            )

            #
            # Playlist rank
            #

            card_ax.text(
                0.95,
                0.85,
                f"PLAYLIST RANK  #{int(row['rank'])}",
                transform=card_ax.transAxes,
                ha="right",
                va="center",
                fontsize=9,
                fontweight="bold",
                color=accent_color,
            )

            #
            # Song title
            #

            # Wrap long song titles onto multiple lines.
            song_title = textwrap.fill(
                str(row["Song"]),
                width=43,
            )

            title_lines = song_title.count("\n") + 1
            title_size = 14 if title_lines <= 2 else 12

            card_ax.text(
                0.055,
                0.64,
                song_title,
                transform=card_ax.transAxes,
                ha="left",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=text_color,
                linespacing=1.1,
            )

            #
            # Primary artist
            #

            card_ax.text(
                0.055,
                0.34,
                f"Artist: {row['primary_artist']}",
                transform=card_ax.transAxes,
                ha="left",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=text_color,
            )

            #
            # Featured artists
            #

            featured_artists = row["featured_artists"]

            if featured_artists:

                featured_text = textwrap.fill(
                    "Featuring: " + ", ".join(featured_artists),
                    width=48,
                )

                card_ax.text(
                    0.055,
                    0.16,
                    featured_text,
                    transform=card_ax.transAxes,
                    ha="left",
                    va="center",
                    fontsize=8.5,
                    color=muted_color,
                    linespacing=1.1,
                )

            #
            # Number of listens
            #

            card_ax.text(
                0.95,
                0.37,
                f"{int(row['Number Listens']):,}",
                transform=card_ax.transAxes,
                ha="right",
                va="center",
                fontsize=23,
                fontweight="bold",
                color=accent_color,
            )

            card_ax.text(
                0.95,
                0.20,
                "LISTENS",
                transform=card_ax.transAxes,
                ha="right",
                va="center",
                fontsize=8,
                fontweight="bold",
                color=muted_color,
            )

        return fig, card_axes


    def metric_listening_concentration(self):
        """
        Report how much listening was accounted for by each section of the
        playlist.
        TODO: do similar for artists?

        Returns
            (tuple) Figure, axis
        """

        #
        # Prepare the data
        #

        plot_df = self._prepare_listening_concentration()
        num_songs = len(plot_df)

        # Extract the data for plotting.
        x = plot_df["rank"]
        y = plot_df["cumulative_pct"]

        #
        # Calculate headline statistics
        #

        # Percentage of listens accounted for by the top 10 songs.
        top10_pct = plot_df.loc[plot_df["rank"] == 10, "cumulative_pct"]\
            .iloc[0]

        # Determine how many songs account for at least 50% of listens.
        halfway_rank = plot_df.loc[plot_df["cumulative_pct"] >= 50].\
            iloc[0]["rank"]

        #
        # Create the figure
        #
        fig, ax = plt.subplots(figsize=(10, 5.5))

        #
        # Add reference lines
        #

        # Vertical reference lines at the top 5, 10, and 25 songs.
        for rank in [5, 10, 25]:
            point = plot_df.loc[plot_df["rank"] == rank]
            if point.empty:
                continue
            pct = point["cumulative_pct"].iloc[0]
            ax.vlines(
                rank,
                0,
                pct,
                color="0.75",
                linestyle="--",
                linewidth=0.9,
                zorder=1,
            )

        # Horizontal reference line at 50%.
        ax.axhline(
            50,
            color="0.65",
            linestyle=":",
            linewidth=1,
            zorder=1,
        )

        #
        # Plot the cumulative percentage
        #

        # Include the origin (0 songs, 0% of listens).
        x_plot = [0] + x.tolist()
        y_plot = [0] + y.tolist()

        line, = ax.plot(
            x_plot,
            y_plot,
            marker="o",
            markersize=3,
            linewidth=1.8,
            zorder=3,
            color=self.cfg.listening_concentration_color
        )

        line_color = line.get_color()

        #
        # Annotate the top 5, 10, and 25 songs
        #
        for i, rank in enumerate([5, 10, 25]):
            point = plot_df.loc[plot_df["rank"] == rank]
            if point.empty:
                continue
            pct = point["cumulative_pct"].iloc[0]

            # Alternate annotation positions to reduce overlap.
            offset_x = -35 if i % 2 == 1 else 0
            offset_y = 20 if i % 2 == 1 else 0
            ax.annotate(
                f"{rank} songs: {pct:.1f}%",
                xy=(rank, pct),
                xytext=(offset_x, offset_y),
                textcoords="offset points",
                fontsize=9,
                ha="left",
                va="bottom" if offset_y > 0 else "top",
                color=line_color,
            )

        #
        # Annotate the 50% reference point
        #
        ax.annotate(
            f"50% reached at {halfway_rank} songs of {len(plot_df)}",
            xy=(halfway_rank, 50),
            xytext=(50, 8),
            textcoords="offset points",
            fontsize=9,
            color=line_color
        )

        #
        # Configure the chart
        #
        ax.set_title("Listening Concentration", fontsize=15, pad=15,
                     color=line_color)
        ax.set_xlabel("Number of Songs (ranked by number of listens)")
        ax.set_ylabel("Cumulative Percentage of Listens")
        ax.set_xlim(0, num_songs)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(0, num_songs + 1, 10))
        ax.set_yticks(range(0, 101, 10))
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        #
        # Add headline statistics
        #
        headline =\
            f"Your top 10 songs account for {top10_pct:.1f}% of listens. "\
            f"Your top {halfway_rank} songs account for at least 50%."
        fig.text(
            0.5,
            0.91,
            headline,
            ha="center",
            fontsize=10,
            color=line_color
        )
        fig.tight_layout(rect=[0, 0, 1, 0.88])

        return fig, ax


    def metric_artist_listening_concentration(self):
        """
        Plot cumulative listening concentration by artist.

        Returns:
            fig: Matplotlib figure.
            ax: Matplotlib axes.
        """

        concentration_df = self._prepare_artist_listening_concentration()

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.set_title("Artist Listening Concentration")

        # Handle empty or invalid data.
        if (
            concentration_df.empty
            or concentration_df["cumulative_pct"].isna().all()
        ):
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
            color=self.cfg.artist_listening_concentration_color
        )

        # Reference line for 50% of attributed listens.
        ax.axhline(
            50,
            color="0.5",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
            label="50% of listens",
        )

        ax.set_xlim(0, len(concentration_df))
        ax.set_ylim(0, 100)

        ax.set_xlabel("Number of Top Artists")
        ax.set_ylabel("Cumulative Share of Artist-Attributed Listens (%)")

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax.grid(
            linestyle=":",
            alpha=0.5,
        )

        ax.set_axisbelow(True)

        ax.legend(frameon=False)

        fig.tight_layout()

        return fig, ax


    def metric_artist_breadth_vs_depth(self, log_threshold:float=5.0):
        """
        Report the relationship between artist breadth (the number of tracks
        featuring the artist) and depth (total listens to songs featuring the
        artist).

        If the artist with the most listens has at least `log_threshold` times
        as many listens as the 75th percentile, the Y-axis of the scatter plot
        (number of listens) will use a log scale.

        Parameters
            log_threshold (float): Threshold for using log scale on the Y-axis.

        Returns
            (tuple) - Figure, axis

        Raises
            ValueError: If log_threshold is not greater than 1.
            ValueError: If there is no data to plot.
        """
        if log_threshold <= 1:
            raise ValueError(f"log_threshold was {log_threshold}, but must be "\
                "greater than 1.")

        #
        # Prepare the data
        #
        plot_df = self._prepare_artist_metrics()
        if plot_df.empty:
            raise ValueError("No artist data available for plotting.")

        # Extract the listen counts.
        listens_series = plot_df["total_listens"]

        #
        # Detect massive outliers
        #

        q75 = listens_series.quantile(0.75)
        max_listens = listens_series.max()
        outlier_ratio = max_listens / q75 if q75 > 0 else float("inf")
        use_log = outlier_ratio >= log_threshold

        # A logarithmic axis requires strictly positive values.
        if use_log and (listens_series <= 0).any():
            raise ValueError(
                "Cannot use logarithmic scale: listen counts must "
                "all be greater than zero."
            )

        #
        # Create the figure
        #
        fig, ax = plt.subplots(figsize=(10, 6))

        #
        # Create the scatter plot
        #
        ax.scatter(
            plot_df["track_count"],
            plot_df["total_listens"],
            s=55,
            color=self.cfg.breadth_v_depth_color,
            alpha=0.7,
            edgecolors="white",
            linewidths=0.5
        )

        #
        # Configure the axes
        #

        ax.set_title(
            "Artist Breadth vs. Popularity",
            fontsize=15,
            pad=15,
            color=self.cfg.breadth_v_depth_color
        )
        ax.set_xlabel("Number of Tracks Featuring the Artist")
        ax.set_ylabel("Total Listens to Tracks Featuring the Artist")

        # Use integer tick locations on the horizontal axis.
        ax.xaxis.set_major_locator(
            MaxNLocator(integer=True, nbins=10)
        )

        # Format listen counts with thousands separators.
        ax.yaxis.set_major_formatter(
            StrMethodFormatter("{x:,.0f}")
        )

        ax.set_xlim(left=0)

        # Switch the vertical axis to logarithmic scale if threshold was met.
        if use_log:
            ax.set_yscale("log")
            ax.set_ylabel(
                "Total Listens to Tracks Featuring the Artist (log scale)"
            )
        else:
            ax.set_ylim(bottom=0)

        #
        # Styling
        #
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()

        return fig, ax

    
    def metric_artist_extremes(self):
        """
        Report on 'artist extremes', which is defined is the least popular 
        and most popular artist (by number of listens) for each distinct
        number of featured tracks. That is: the least popular and most 
        popular artist featuring on 1 track, the least popular and most
        popular artist featuring on 2 tracks, etc.

        Returns
            (tuple) - Figure, axis
        """

        #
        # Prepare the data.
        #
        table_df = self._prepare_artist_extremes()

        #
        # Create the figure
        #

        # Adjust the figure height based on the number of rows.
        fig_width = 12
        tmp_fig_height = 4
        fig, ax = plt.subplots(figsize=(fig_width, tmp_fig_height))
        ax.set_axis_off()

        #
        # Create the table
        #
        table_bbox = [0.02, 0.13, 0.96, 0.77]
        table = ax.table(
            cellText=table_df.values,
            colLabels=table_df.columns,
            colWidths=[0.13, 0.17, 0.35, 0.35],
            cellLoc="left",
            colLoc="left",
            bbox=table_bbox,
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)

        #
        # Format the table
        #
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#D9DEE7")
            cell.set_linewidth(0.7)
            cell.get_text().set_va("center")

            if row == 0:
                # Header.
                cell.set_facecolor("#27364A")
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            else:
                # Alternating row backgrounds.
                cell.set_facecolor(
                    "#F0F3F7" if row % 2 == 0 else "white"
                )

                # Center the numerical columns.
                if col in (0, 1):
                    cell.get_text().set_ha("center")

        # Render the initial table to establish its dimensions.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # Identify the artist-name columns by name.
        # This works regardless of whether Most/Fewest are swapped.
        wrap_cols = [
            table_df.columns.get_loc(col)
            for col in ["Most Listens", "Fewest Listens"]
        ]

        # Wrap the text in each data row.
        for row in range(1, len(table_df) + 1):
            for col in wrap_cols:
                self._wrap_cell_text(table[row, col], renderer)

        # Render again so we can measure the wrapped text.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        row_heights = {}
        for row in range(len(table_df) + 1):
            # Find the height of the tallest text element in this row.
            text_heights = [
                table[row, col].get_text().get_window_extent(renderer).height
                for col in range(len(table_df.columns))
            ]

            # Convert the measured pixel height to inches.
            text_height = max(text_heights) / fig.dpi

            # Add vertical padding proportional to the font size.
            font_size = max(
                table[row, col].get_text().get_fontsize()
                for col in range(len(table_df.columns))
            )
            vertical_padding = 0.5 * font_size / 72
            row_heights[row] = text_height + vertical_padding

        for row, height in row_heights.items():
            for col in range(len(table_df.columns)):
                table[row, col].set_height(height)

        # Total physical height required by all table rows.
        required_table_height = sum(row_heights.values())

        # Fraction of figure height occupied by the axes.
        axes_height_fraction = ax.get_position().height

        # Fraction of axes height occupied by the table.
        table_height_fraction = table_bbox[3]

        # Calculate the required figure height.
        fig_height = required_table_height / (
            axes_height_fraction * table_height_fraction
        )

        fig_height = max(4.0, fig_height)
        fig.set_size_inches(fig_width, fig_height, forward=True)

        # Final render.
        fig.canvas.draw()

        #
        # Add explanatory footnotes
        #
        fig.text(
            0.5,
            0.075,
            "Collaborative tracks receive full listen credit "
            "for every credited artist.",
            ha="center",
            fontsize=8,
            color="0.7",
        )
        fig.text(
            0.5,
            0.045,
            "Artists sharing an extreme are listed together. "
            "A dash indicates only one artist in that group.",
            ha="center",
            fontsize=8,
            color="0.7",
        )

        return fig, ax


    def _prepare_artist_metrics(self) -> pd.DataFrame:
        """
        Calculate listening metrics for each artist and returns a DataFrame
        with one row per artist. Columns indicate the artist, number of 
        songs featuring that artist, and number of listens to the artist 
        across all songs.

        Collaborative tracks receive full listen credit for each contributing
        artist.

        Returns
            (pd.DataFrame) - A DataFrame containing metrics for artist with the
            following columns
                - artist_key    (str)
                - Artist        (str)
                - track_count   (int)
                - total_listens (int)
        """
        # Ensure each artist/track relationship appears only once.
        artist_df = self.artist_df\
            .dropna(subset=["artist_key", "track_key"])\
            .drop_duplicates(["artist_key", "track_key"])

        # Calculate artist-level metrics.
        artist_metrics = artist_df\
            .groupby("artist_key", as_index=False, sort=False)\
            .agg(
                Artist=("Artist", "first"),
                track_count=("track_key", "nunique"),
                total_listens=("Number Listens", "sum"),
            )\
            .sort_values(
                ["total_listens", "Artist"],
                ascending=[False, True],
            )\
            .reset_index(drop=True)

        return artist_metrics


    def _prepare_song_artist_labels(self) -> pd.DataFrame:
        """
        Aggregates all contributing artist names for each track.

        Returns
            (pd.DataFrame) A DataFrame containing one row per song, with the
            following columns:
                - track_key (int)
                - Artists (comma-separated artist names) (str)
        """
        return self.song_artists_df\
            .groupby("track_key", sort=False)["Artist"]\
            .agg(", ".join)\
            .rename("Artists")\
            .reset_index()\


    def _prepare_wildcards(self, num_wildcards:int=3, seed:int=42):
        """
        Select wildcard songs.

        A song is eligible if its primary artist appears on exactly one
        distinct track in the playlist.

        Eligible songs are sorted by playlist rank, divided into approximately
        equal-sized groups, and one song is randomly selected from each group.

        Parameters
            num_wildcards (int): The number of wildcard songs to return. If
                this many wildcards are not available, then the maximum number
                that are eligible will be returned instead.
            seed (int): RNG seed.

        Returns
            (pandas.DataFrame, int) DataFrame containing the wildcard songs, with
            the following columns:
                - track_key          (int)
                - rank               (int)
                - Song               (str)
                - Number Listens     (int)
                - primary_artist_key (str)
                - primary_artist     (str)
                - featured_artists   (list)
            and the number of wildcards in the dataframe

        Raises
            ValueError: If num_wildcards is less than 1.
        """
        if num_wildcards < 1:
            raise ValueError("num_wildcards must be at least 1.")

        #
        # Determine the artists associated with each track.
        #

        # Retain the original artist ordering while collecting both
        # canonical display names and normalized artist identifiers.
        artists_by_track_df = self.song_artists_df\
            .dropna(subset=["track_key", "artist_key"])\
            .drop_duplicates(["track_key", "artist_key"])\
            .groupby("track_key", sort=False)\
            .agg(
                artists=("Artist", list),
                artist_keys=("artist_key", list),
            )\
            .reset_index()

        # Count the number of distinct tracks featuring each artist.
        # This includes both primary and featured appearances.
        artist_track_counts = (
            self.song_artists_df
            .dropna(subset=["track_key", "artist_key"])
            .groupby("artist_key")["track_key"]
            .nunique()
        )

        #
        # Identify eligible wildcard songs.
        #

        # Attach the artist information to each track.
        wildcards_df = self.songs_df.merge(
            artists_by_track_df,
            on="track_key",
            how="inner",
            validate="one_to_one",
        )

        # The first artist is the primary artist.
        wildcards_df["primary_artist"] = wildcards_df["artists"].str[0]
        wildcards_df["primary_artist_key"] = wildcards_df["artist_keys"].str[0]

        # Look up the number of distinct tracks featuring each primary artist.
        wildcards_df["artist_track_count"] = \
            wildcards_df["primary_artist_key"]\
            .map(artist_track_counts)

        # Only songs whose primary artist appears on exactly one track qualify.
        wildcards_df = wildcards_df.loc[
            wildcards_df["artist_track_count"] == 1
        ].copy()

        # Sort eligible songs from highest to lowest playlist rank.
        wildcards_df = wildcards_df\
            .sort_values("rank", ascending=True, kind="stable")\
            .reset_index(drop=True)

        # Ensure there are enough eligible songs.
        if len(wildcards_df) < num_wildcards:
            num_wildcards = len(wildcards_df)

        #
        # Divide eligible songs into ranking groups and select wildcards.
        #

        # Divide eligible songs into approximately equal-sized groups.
        chunks = np.array_split(
            np.arange(len(wildcards_df)),
            num_wildcards,
        )

        # Initialize a reproducible random number generator.
        rng = np.random.default_rng(seed)

        # Randomly select one song from each group.
        selected_positions = [
            rng.choice(chunk) for chunk in chunks
        ]

        selected_wildcards_df = (
            wildcards_df.iloc[selected_positions].copy()
        )

        #
        # Prepare the output.
        #

        # Featured artists are all artists after the primary artist.
        selected_wildcards_df["featured_artists"] =\
            selected_wildcards_df["artists"]\
            .map(lambda artists: artists[1:])

        return (
            selected_wildcards_df[
                [
                    "track_key",
                    "rank",
                    "Song",
                    "Number Listens",
                    "primary_artist_key",
                    "primary_artist",
                    "featured_artists",
                ]
            ].reset_index(drop=True),
            num_wildcards
        )


    def _prepare_listening_concentration(self):
        """
        Constructs and returns the DataFrame storing listening concentration
        metrics.

        Returns
            (pandas.DataFrame) - DataFrame with listening concentration 
            metrics. Columns are:
                track_key (int)
                song_position (int)
                Song (str)
                Number Listens (int)
                cumulative_listens (int)
                cumulative_pct (float)
        """

        # Select the relevant columns and make a copy.
        plot_df = self.songs_df[
            ["track_key", "rank", "Song", "Number Listens"]
        ].copy()

        # Sort by listens, highest to lowest.
        plot_df = plot_df.sort_values(
                ["Number Listens", "rank"],
                ascending=[False, True],
            )\
            .reset_index(drop=True)

        # Calculate total listens across all songs.
        total_listens = plot_df["Number Listens"].sum()

        if total_listens <= 0:
            raise ValueError("Total listens must be greater than zero.")

        # Calculate cumulative listens.
        plot_df["cumulative_listens"] = (
            plot_df["Number Listens"].cumsum()
        )

        # Calculate cumulative percentage of total listens.
        plot_df["cumulative_pct"] = (
            plot_df["cumulative_listens"] / total_listens * 100
        )

        return plot_df


    def _prepare_artist_listening_concentration(self) -> pd.DataFrame:
        """
        Prepare cumulative listening concentration data by artist.

        Artists are sorted by total attributed listens, from highest
        to lowest.

        Percentages are calculated relative to the sum of all
        artist-attributed listens. Collaborative tracks receive
        full listen credit for each credited artist.

        Returns one row per artist, containing:
            - artist_key
            - rank
            - Artist
            - track_count
            - total_listens
            - cumulative_listens
            - cumulative_pct
        """

        artist_metrics_df = self._prepare_artist_metrics().copy()

        columns = [
            "artist_key",
            "rank",
            "Artist",
            "track_count",
            "total_listens",
            "cumulative_listens",
            "cumulative_pct",
        ]

        if artist_metrics_df.empty:
            return pd.DataFrame(columns=columns)

        # Sort artists by total attributed listens.
        artist_metrics_df = artist_metrics_df.sort_values(
            ["total_listens", "Artist"],
            ascending=[False, True],
            kind="stable",
        ).reset_index(drop=True)

        # Assign ranking positions.
        artist_metrics_df.insert(
            0,
            "rank",
            range(1, len(artist_metrics_df) + 1),
        )

        # Calculate cumulative listens.
        artist_metrics_df["cumulative_listens"] = (
            artist_metrics_df["total_listens"].cumsum()
        )

        # Calculate cumulative percentage.
        total_listens = artist_metrics_df["total_listens"].sum()

        if total_listens > 0:
            artist_metrics_df["cumulative_pct"] = (
                artist_metrics_df["cumulative_listens"]
                / total_listens
                * 100
            )
        else:
            artist_metrics_df["cumulative_pct"] = np.nan

        return artist_metrics_df[columns]


    def _prepare_artist_extremes(self):
        """
        Returns a DataFrame containing information on 'artist extremes'.

        The DataFrame contains the least popular and most popular artist (by
        number of listens) for each distinct number of featured tracks. That
        is: the least popular and most popular artist featuring on 1 track,
        the least popular and most popular artist featuring on 2 tracks, etc.

        If two artists have equal popularity, they are both reported in the
        extreme rather than choosing one arbitrarily.

        Returns
            (pandas.DataFrame) - A Dataframe containing 'artist extremes'
            values, with the following columns:
                - Tracks            (int)
                - Number of Artists (int)
                - Most Listens      (str)
                - Fewest Listens    (str)
        """

        # Get the artist metrics calculated for the scatter plot.
        artist_metrics = self._prepare_artist_metrics()
        if artist_metrics.empty:
            raise ValueError("No artist data available.")

        # Group artists by the number of distinct tracks they feature on.
        rows = []
        for track_count, group in artist_metrics.groupby(
            "track_count",
            sort=True,
        ):
            max_listens = group["total_listens"].max()
            min_listens = group["total_listens"].min()

            # Format the artists sharing an extreme listen count.
            def format_artists(value):
                artists = group.loc[
                        group["total_listens"] == value,
                        "Artist",
                    ]\
                    .sort_values()\
                    .tolist()
                names = ", ".join(artists)
                suffix = " each" if len(artists) > 1 else ""
                return f"{names} ({value:,.0f}{suffix})"

            # If only one artist has this track count, there is no
            # meaningful comparison for the fewest-listens column.
            fewest = "—" if len(group) == 1\
                else format_artists(min_listens)

            rows.append({
                "Tracks": track_count,
                "Number of Artists": len(group),
                "Fewest Listens": fewest,
                "Most Listens": format_artists(max_listens),
            })

        return pd.DataFrame(rows)


    @staticmethod
    def _wrap_text_to_width(text_obj, renderer, max_width):
        """
        Wrap a Matplotlib Text object to fit within a specified width.

        The text object is modified in-place.

        Parameters
            text_obj (matplotlib.text.Text): Text object to wrap.
            renderer: Matplotlib renderer used to measure text.
            max_width (float): Maximum line width, in display pixels.

        Returns
            (int) Number of newline-separated lines in the modified text_obj
        """
        words = text_obj.get_text().split()

        if not words:
            text_obj.set_text("")
            return 0

        lines = []
        current_line = ""
        for word in words:
            candidate = f"{current_line} {word}".strip()

            # Temporarily set the candidate so we can measure its actual width.
            text_obj.set_text(candidate)
            text_width = text_obj.get_window_extent(renderer).width
            if not current_line or text_width <= max_width:
                current_line = candidate
            else:
                lines.append(current_line)
                current_line = word

        if current_line:
            lines.append(current_line)

        # Replace the original text with the wrapped version.
        text_obj.set_text("\n".join(lines))

        return len(lines)


    @staticmethod
    def _wrap_cell_text(cell, renderer, padding=4):
        """
        Wrap the text inside a Matplotlib table cell.

        Calculates the available width based on the actual cell dimensions
        and delegates the wrapping to _wrap_text_to_width().

        Parameters
            cell (matplotlib.table.Cell): Table cell containing the text.
            renderer: Matplotlib renderer used to measure text.
            padding (float): Additional horizontal padding, in pixels.

        Returns
            (int): Number of lines in the resulting text.
        """
        # Determine the available width inside the cell.
        cell_width = cell.get_window_extent(renderer).width

        available_width = (
            cell_width * (1 - 2 * cell.PAD) - padding
        )

        # Delegate the actual wrapping to the shared implementation.
        return PlaylistHelper._wrap_text_to_width(
            cell.get_text(),
            renderer,
            available_width,
        )


    def make_pdf_report(self, outfile_name: Path):
        """
        Convenience function to call all the Class's metric* functions and
        write a PDF report containing the plots returned by each.

        Parameters
            outfile_name (Path): Path to file where PDF will be written
        """

        with PdfPages(outfile_name) as pdf:
            if self.cfg.most_played_songs:
                fig, ax1, ax2 = self.metric_most_played_songs()
                self._save_figure(pdf, fig)
            if self.cfg.top_artists:
                fig, ax1, ax2, ax3, ax4 = self.metric_top_artists()
                self._save_figure(pdf, fig)
            if self.cfg.fav_songs_per_artist:
                fig, ax = self.metric_fav_songs_per_artist()
                self._save_figure(pdf, fig)
            if self.cfg.wildcards:
                fig, ax = self.metric_wildcards(
                    num_wildcards=self.cfg.num_wildcards,
                    seed=self.cfg.wildcard_seed
                )
                if fig is not None:
                    self._save_figure(pdf, fig)
            if self.cfg.listening_concentration:
                fig, ax = self.metric_listening_concentration()
                self._save_figure(pdf, fig)
            if self.cfg.artist_listening_concentration:
                fig, ax = self.metric_artist_listening_concentration()
                self._save_figure(pdf, fig)
            if self.cfg.artist_depth_v_breadth:
                fig, ax = self.metric_artist_breadth_vs_depth(
                    log_threshold=self.cfg.breadth_v_depth_outlier_thresh
                )
                self._save_figure(pdf, fig)
            if self.cfg.artist_extremes:
                fig, ax = self.metric_artist_extremes()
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



# 6. Example analyses

# Summary statistics for artist credits
#print(artist_df["Artist"].describe())

# Number of playlist entries credited to each artist
#print(
#    artist_df.groupby("Artist")["track_key"]
#    .nunique()
#    .sort_values(ascending=False)
#)

# Total listens on songs featuring each artist
#print(
#    artist_df.groupby("Artist")["Number Listens"]
#    .sum()
#    .sort_values(ascending=False)
#)


# TODO when done, put in Google Colab - cell with config at top, different cell for each plot, clearly stated in comment what the plot will show. Instructions, or GUI to choose file
