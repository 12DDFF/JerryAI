"""Face recognition pipeline for Jerry AI.

Structure:
  extractor.py — detect faces in video frames, extract embeddings
  clusterer.py — group face embeddings into per-person clusters (HDBSCAN)
  cast_fetcher.py — pull cast list + reference headshots from TMDB/Douban/Wiki
  matcher.py — auto-match clusters to known cast via embedding similarity
  timeline_builder.py — merge clusters + cast matches into per-timestamp timeline
  labeler.py — burn bbox+name overlays onto a copy of the movie
"""
