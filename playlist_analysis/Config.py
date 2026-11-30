from dataclasses import dataclass

# See https://matplotlib.org/stable/gallery/color/named_colors.html
# for all color options

@dataclass
class Config:
    ###########################################################################
    # Individual Configs
    ###########################################################################

    # Configs for 'most played songs' metrics
    num_top_songs: int              = 10
    top_songs_bar_color: str        = "tab:blue"
    top_songs_bar_txt_color: str    = "white"

    # Configs for 'top songs from top artists' metrics
    top_songs_from_artists_num_songs: int   = 2
    top_songs_from_artists_num_artists: int = 3
    top_songs_hist_color: str               = "tab:pink"

    # Configs for 'top artists' metrics
    num_top_artists: int            = 5
    top_artists_color: str          = "tab:red"
    top_artists_dist_color: str     = "tab:green"

    # Configs for 'wildcards'
    num_wildcards: int              = 3
    wildcard_seed: int              = 43

    # Configs for 'listening concentration' metrics
    listening_concentration_color: str      = "tab:purple"

    # Configs for 'artist-listening concentration' metrics
    artist_listening_concentration_color: str = "tab:orange"

    # Configs for 'artist breadth vs depth' metrics
    breadth_v_depth_color: str              = "tab:blue"
    breadth_v_depth_outlier_thresh: float   = 5.0

    # Configs for 'artist extremes' metrics (complements breadth v depth)
    # None

    # Which metrics to report on
    most_played_songs: bool         = True
    fav_songs_per_artist: bool      = True
    top_artists: bool               = True
    wildcards: bool                 = True
    listening_concentration: bool   = True
    artist_listening_concentration:bool = True
    artist_depth_v_breadth: bool    = True
    artist_extremes: bool           = True

    ###########################################################################
    # Comparison Configs
    ###########################################################################

    # Playlist Display Names
    pl_a_name:str                   = "Person A"
    pl_b_name:str                   = "Person B"

    pl_a_color:str                  = "tab:blue"
    pl_b_color:str                  = "tab:pink"
    pl_a_txt_color:str              = "white"
    pl_b_txt_color:str              = "white"

    # Configs for summary statistics
    # None

    # Configs for top songs
    num_top_songs_shared: int       = 5

    # Configs for top artists
    num_top_artists_shared:int      = 5

    # Configs for shared songs with their ranking
    max_shared_songs:int            = 10

    # Configs for shared songs with their ranking
    max_shared_artists:int          = 10

    # Configs for shared listening distribution
    # None

    # Configs for shared song-listening concentration
    # None

    # Configs for shared artist-listening concentration
    # None

    # Configs for songs from the same artist
    max_shared_artists_w_songs: int     = 5
    max_songs_per_shared_artist: int    = 5

    # Which metrics to report on
    shared_summary_stats:bool           = True
    shared_top_songs:bool               = True
    shared_top_artists:bool             = True
    shared_songs:bool                   = True
    shared_artists:bool                 = True
    shared_listening_dist:bool          = True
    shared_song_listening_conc:bool     = True
    shared_artist_listening_conc:bool   = True
    shared_artists_w_songs:bool         = True    
    
