Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 4 items.

=== ITEM id=bd68763fe768daef ===
Gold sentences and facts:
Sentence 0: Season Team League Conference Division Regular season Postseason Results Awards Head coaches Finish Wins Losses Ties 1960 1960 NFL Western 7th 0 11 Tom Landry 1961 1961 NFL Eastern 6th 9 Tom Landry 1962 1962 NFL Eastern 5th 5 8 Tom Landry 1963 1963 NFL Eastern 5th 10 0 Tom Landry 1964 1964 NFL Eastern 5th 5 8 Tom Landry 1965 1965 NFL Eastern 2nd 7 7 0 Tom Landry 1966 1966 NFL Eastern 1st 10 Lost NFL Championship Game ( Packers ) 34 -- 27 Tom Landry ( COY ) Tom Landry 1967 1967 NFL Eastern Capitol 1st 9 5 0 Won Conference Playoffs ( Browns ) 52 -- 14 Lost NFL Championship Game ( Packers ) 21 -- 17 Tom Landry 1968 1968 NFL Eastern Capitol 1st 12 0 Lost Conference Playoffs ( Browns ) 31 -- 20 Tom Landry 1969 1969 NFL Eastern Capitol 1st 11 Lost Conference Playoffs ( Browns ) 38 -- 14 Calvin Hill ( OROY ) Tom Landry 1970 1970 NFL NFC East 1st 10 0 Won Divisional Playoffs ( Lions ) 5 -- 0 Won Conference Championship ( 49ers ) 17 -- 10 Lost Super Bowl V ( Colts ) 16 -- 13 Chuck Howley ( SB MVP ) Tom Landry 1971 1971 NFL NFC East 1st 11 0 Won Divisional Playoffs ( Vikings ) 20 -- 12 Won Conference Championship ( 49ers ) 14 -- 3 Won Super Bowl VI ( 1 ) ( Dolphins ) 24 -- 3 Roger Staubach ( SB MVP ) Tom Landry 1972 1972 NFL NFC East 2nd 10 0 Won Divisional Playoffs ( 49ers ) 30 -- 28 Lost Conference Championship ( Redskins ) 26 -- 3 Tom Landry 1973 1973 NFL NFC East 1st 10 0 Won Divisional Playoffs ( Rams ) 27 -- 26 Lost Conference Championship ( Vikings ) 27 -- 10 Tom Landry NFL NFC East 3rd 8 6 0 Tom Landry NFL NFC East 2nd 10 0 Won Divisional Playoffs ( Vikings ) 17 -- 14 Won Conference Championship ( Rams ) 37 -- 7 Lost Super Bowl X ( Steelers ) 21 -- 17 Tom Landry 1976 1976 NFL NFC East 1st 11 0 Lost Divisional Playoffs ( Rams ) 14 -- 12 Tom Landry 1977 1977 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Bears ) 37 -- 7 Won Conference Championship ( Vikings ) 23 -- 6 Won Super Bowl XII ( 2 ) ( Broncos ) 27 -- 10 Tony Dorsett ( OROY ) Harvey Martin ( DPOY , SB MVP ) Randy White ( SB MVP ) Tom Landry 1978 1978 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Falcons ) 27 -- 20 Won Conference Championship ( Rams ) 28 -- 0 Lost Super Bowl XIII ( Steelers ) 35 -- 31 Tom Landry 1979 1979 NFL NFC East 1st 11 5 0 Lost Divisional Playoffs ( Rams ) 21 -- 19 Tom Landry 1980 1980 NFL NFC East 2nd 12 0 Won Wild Card Playoffs ( Rams ) 34 -- 17 Won Divisional Playoffs ( Falcons ) 30 -- 27 Lost Conference Championship ( Eagles ) 20 -- 7 Tom Landry 1981 1981 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Buccaneers ) 38 -- 0 Lost Conference Championship ( 49ers ) 28 -- 27 Tom Landry 1982 1982 NFL NFC 2nd 6 0 Won Wild Card Playoffs ( Buccaneers ) 30 -- 17 Won Divisional Playoffs ( Packers ) 37 -- 26 Lost Conference Championship ( Redskins ) 31 -- 17 Tom Landry NFL NFC East 2nd 12 0 Lost Wild Card Playoffs ( Rams ) 24 -- 17 Tom Landry 1984 1984 NFL NFC East 4th 9 7 0 Tom Landry 1985 1985 NFL NFC East 1st 10 6 0 Lost Divisional Playoffs ( Rams ) 20 -- 0 Tom Landry 1986 1986 NFL NFC East 3rd 7 9 0 Tom Landry NFL NFC East 4th 7 8 0 Tom Landry 1988 1988 NFL NFC East 5th 13 0 Tom Landry 1989 1989 NFL NFC East 5th 15 0 Jimmy Johnson 1990 1990 NFL NFC East 4th 7 9 0 Emmitt Smith ( OROY ) Jimmy Johnson ( COY ) Jimmy Johnson 1991 1991 NFL NFC East 2nd 11 5 0 Won Wild Card Playoffs ( Bears ) 17 -- 13 Lost Divisional Playoffs ( Lions ) 38 -- 6 Jimmy Johnson 1992 1992 NFL NFC East 1st 13 0 Won Divisional Playoffs ( Eagles ) 34 -- 10 Won Conference Championship ( 49ers ) 30 -- 20 Won Super Bowl XXVII ( 3 ) ( Bills ) 52 -- 17 Troy Aikman ( SB MVP ) Jimmy Johnson 1993 1993 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Packers ) 27 -- 17 Won Conference Championship ( 49ers ) 38 -- 21 Won Super Bowl XXVIII ( 4 ) ( Bills ) 30 -- 13 Emmitt Smith ( MVP , SB MVP ) Jimmy Johnson 1994 1994 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Packers ) 35 -- 9 Lost Conference Championship ( 49ers ) 38 -- 28 Barry Switzer 1995 1995 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Eagles ) 30 -- 11 Won Conference Championship ( Packers ) 38 -- 27 Won Super Bowl XXX ( 5 ) ( Steelers ) 27 -- 17 Larry Brown ( SB MVP ) Barry Switzer NFL NFC East 1st 10 6 0 Won Wild Card Playoffs ( Vikings ) 40 -- 15 Lost Divisional Playoffs ( Panthers ) 26 -- 17 Barry Switzer 1997 1997 NFL NFC East 4th 6 10 0 Barry Switzer 1998 1998 NFL NFC East 1st 10 6 0 Lost Wild Card Playoffs ( Cardinals ) 20 -- 7 Chan Gailey 1999 1999 NFL NFC East 2nd 8 8 0 Lost Wild Card Playoffs ( Vikings ) 27 -- 10 Chan Gailey 2000 2000 NFL NFC East 4th 5 11 0 Dave Campo 2001 2001 NFL NFC East 5th 5 11 0 Dave Campo 2002 2002 NFL NFC East 4th 5 11 0 Dave Campo 2003 2003 NFL NFC East 2nd 10 6 0 Lost Wild Card Playoffs ( Panthers ) 29 -- 10 Bill Parcells NFL NFC East 3rd 6 10 0 Bill Parcells 2005 2005 NFL NFC East 3rd 9 7 0 Bill Parcells 2006 2006 NFL NFC East 2nd 9 7 0 Lost Wild Card Playoffs ( Seahawks ) 21 -- 20 Bill Parcells 2007 2007 NFL NFC East 1st 13 0 Lost Divisional Playoffs ( Giants ) 21 -- 17 Greg Ellis ( CBPOY ) Wade Phillips 2008 2008 NFL NFC East 3rd 9 7 0 Wade Phillips 2009 2009 NFL NFC East 1st 11 5 0 Won Wild Card Playoffs ( Eagles ) 34 -- 14 Lost Divisional Playoffs ( Vikings ) 34 -- 3 Wade Phillips NFL NFC East 3rd 6 10 0 Wade Phillips ( 1 -- 7 ) Jason Garrett ( 5 -- 3 ) 2011 2011 NFL NFC East 3rd 8 8 0 Jason Garrett 2012 2012 NFL NFC East 3rd 8 8 0 Jason Witten ( WP MOY ) Jason Garrett 2013 2013 NFL NFC East 2nd 8 8 0 Jason Garrett 2014 2014 NFL NFC East 1st 12 0 Won Wild Card Playoffs ( Lions ) 24 -- 20 Lost Divisional Playoffs ( Packers ) 26 -- 21 DeMarco Murray ( OPOY ) Jason Garrett 2015 2015 NFL NFC East 4th 12 0 Jason Garrett 2016 2016 NFL NFC East 1st 13 0 Lost Divisional Playoffs ( Packers ) 34 -- 31 Dak Prescott ( OROY ) Jason Garrett ( COY ) Jason Garrett 2017 2017 NFL NFC East 2nd 9 7 0 Jason Garrett Total 502 374 6 All - time regular season record ( 1960 -- 2017 ) 34 27 0 All - time postseason record ( 1960 -- 2017 ) 536 401 6 All - time regular season and postseason record ( 1960 -- 2017 ) 5 NFL Championships , 10 Conference Championships , 22 Divisional Championships
  Fact 0.0: The table row for 1960 lists the league as NFL, the conference as Western, a 7th-place finish, 0 wins and 11 losses, with head coach Tom Landry.
  Fact 0.1: The table row for 1961 lists the league as NFL, the conference as Eastern, a 6th-place finish, and 9 wins, with head coach Tom Landry.
  Fact 0.2: The table row for 1962 lists the league as NFL, the conference as Eastern, a 5th-place finish, 5 wins and 8 losses, with head coach Tom Landry.
  Fact 0.3: The table row for 1963 lists the league as NFL, the conference as Eastern, a 5th-place finish, 10 wins and 0 losses, with head coach Tom Landry.
  Fact 0.4: The table row for 1964 lists the league as NFL, the conference as Eastern, a 5th-place finish, 5 wins and 8 losses, with head coach Tom Landry.
  Fact 0.5: The table row for 1965 lists the league as NFL, the conference as Eastern, a 2nd-place finish, 7 wins, 7 losses and 0 ties, with head coach Tom Landry.
  Fact 0.6: The table row for 1966 lists the league as NFL, the conference as Eastern, a 1st-place finish, and 10 wins.
  Fact 0.7: In 1966, the team lost the NFL Championship Game to the Packers, 34-27.
  Fact 0.8: In 1966, Tom Landry was listed as Coach of the Year (COY).
  Fact 0.9: In 1966, Tom Landry was the head coach.
  Fact 0.10: The table row for 1967 lists the league as NFL, the conference as Eastern Capitol, a 1st-place finish, and 9 wins, 5 losses and 0 ties, with head coach Tom Landry.
  Fact 0.11: In 1967, the team won the Conference Playoffs against the Browns, 52-14.
  Fact 0.12: In 1967, the team lost the NFL Championship Game to the Packers, 21-17.
  Fact 0.13: The table row for 1968 lists the league as NFL, the conference as Eastern Capitol, a 1st-place finish, 12 wins and 0 losses, with head coach Tom Landry.
  Fact 0.14: In 1968, the team lost the Conference Playoffs to the Browns, 31-20.
  Fact 0.15: The table row for 1969 lists the league as NFL, the conference as Eastern Capitol, a 1st-place finish, and 11 wins, with head coach Tom Landry.
  Fact 0.16: In 1969, the team lost the Conference Playoffs to the Browns, 38-14.
  Fact 0.17: In 1969, Calvin Hill won the Offensive Rookie of the Year (OROY) award.
  Fact 0.18: The table row for 1970 lists the league as NFL, the conference as NFC East, a 1st-place finish, 10 wins and 0 losses, with head coach Tom Landry.
  Fact 0.19: In 1970, the team won the Divisional Playoffs against the Lions, 5-0.
  Fact 0.20: In 1970, the team won the Conference Championship against the 49ers, 17-10.
  Fact 0.21: In 1970, the team lost Super Bowl V to the Colts, 16-13.
  Fact 0.22: In 1970, Chuck Howley was named Super Bowl MVP (SB MVP).
  Fact 0.23: The table row for 1971 lists the league as NFL, the conference as NFC East, a 1st-place finish, 11 wins and 0 losses, with head coach Tom Landry.
  Fact 0.24: In 1971, the team won the Divisional Playoffs against the Vikings, 20-12.
  Fact 0.25: In 1971, the team won the Conference Championship against the 49ers, 14-3.
  Fact 0.26: In 1971, the team won Super Bowl VI against the Dolphins, 24-3.
  Fact 0.27: In 1971, Roger Staubach was named Super Bowl MVP (SB MVP).
  Fact 0.28: The table row for 1972 lists the league as NFL, the conference as NFC East, a 2nd-place finish, 10 wins and 0 losses, with head coach Tom Landry.
  Fact 0.29: In 1972, the team won the Divisional Playoffs against the 49ers, 30-28.
  Fact 0.30: In 1972, the team lost the Conference Championship to the Redskins, 26-3.
  Fact 0.31: The table row for 1973 lists the league as NFL, the conference as NFC East, a 1st-place finish, 10 wins and 0 losses, with head coach Tom Landry.
  Fact 0.32: In 1973, the team won the Divisional Playoffs against the Rams, 27-26.
  Fact 0.33: In 1973, the team lost the Conference Championship to the Vikings, 27-10.
  Fact 0.34: An unlabeled season row (following 1973) lists the league as NFL, the conference as NFC East, a 3rd-place finish, 8 wins, 6 losses and 0 ties, with head coach Tom Landry.
  Fact 0.35: An unlabeled season row (following 1973) lists the league as NFL, the conference as NFC East, a 2nd-place finish, and 10 wins and 0 losses.
  Fact 0.36: In the season row that follows 1973 with no year label, the team won the Divisional Playoffs against the Vikings, 17-14.
  Fact 0.37: In the season row that follows 1973 with no year label, the team won the Conference Championship against the Rams, 37-7.
  Fact 0.38: In the season row that follows 1973 with no year label, the team lost Super Bowl X to the Steelers, 21-17.
  Fact 0.39: The table row for 1976 lists the league as NFL, the conference as NFC East, a 1st-place finish, 11 wins and 0 losses, with head coach Tom Landry.
  Fact 0.40: In 1976, the team lost the Divisional Playoffs to the Rams, 14-12.
  Fact 0.41: The table row for 1977 lists the league as NFL, the conference as NFC East, a 1st-place finish, 12 wins and 0 losses, with head coach Tom Landry.
  Fact 0.42: In 1977, the team won the Divisional Playoffs against the Bears, 37-7.
  Fact 0.43: In 1977, the team won the Conference Championship against the Vikings, 23-6.
  Fact 0.44: In 1977, the team won Super Bowl XII against the Broncos, 27-10.
  Fact 0.45: In 1977, Tony Dorsett won the Offensive Rookie of the Year (OROY) award.
  Fact 0.46: In 1977, Harvey Martin won the Defensive Player of the Year (DPOY) award and was Super Bowl MVP (SB MVP).
  Fact 0.47: In 1977, Randy White was named Super Bowl MVP (SB MVP).
  Fact 0.48: The table row for 1978 lists the league as NFL, the conference as NFC East, a 1st-place finish, 12 wins and 0 losses, with head coach Tom Landry.
  Fact 0.49: In 1978, the team won the Divisional Playoffs against the Falcons, 27-20.
  Fact 0.50: In 1978, the team won the Conference Championship against the Rams, 28-0.
  Fact 0.51: In 1978, the team lost Super Bowl XIII to the Steelers, 35-31.
  Fact 0.52: The table row for 1979 lists the league as NFL, the conference as NFC East, a 1st-place finish, and 11 wins, 5 losses and 0 ties, with head coach Tom Landry.
  Fact 0.53: In 1979, the team lost the Divisional Playoffs to the Rams, 21-19.
  Fact 0.54: The table row for 1980 lists the league as NFL, the conference as NFC East, a 2nd-place finish, 12 wins and 0 losses, with head coach Tom Landry.
  Fact 0.55: In 1980, the team won the Wild Card Playoffs against the Rams, 34-17.
  Fact 0.56: In 1980, the team won the Divisional Playoffs against the Falcons, 30-27.
  Fact 0.57: In 1980, the team lost the Conference Championship to the Eagles, 20-7.
  Fact 0.58: The table row for 1981 lists the league as NFL, the conference as NFC East, a 1st-place finish, 12 wins and 0 losses, with head coach Tom Landry.
  Fact 0.59: In 1981, the team won the Divisional Playoffs against the Buccaneers, 38-0.
  Fact 0.60: In 1981, the team lost the Conference Championship to the 49ers, 28-27.
  Fact 0.61: The table row for 1982 lists the league as NFL, the conference as NFC, a 2nd-place finish, and a record of 6 and 0, with head coach Tom Landry.
  Fact 0.62: In 1982, the team won the Wild Card Playoffs against the Buccaneers, 30-17.
  Fact 0.63: In 1982, the team won the Divisional Playoffs against the Packers, 37-26.
  Fact 0.64: In 1982, the team lost the Conference Championship to the Redskins, 31-17.
  Fact 0.65: An unlabeled season row (following 1982) lists the league as NFL, the conference as NFC East, a 2nd-place finish, and 12 wins and 0 losses.
  Fact 0.66: In the season row that follows 1982 with no year label, the team lost the Wild Card Playoffs to the Rams, 24-17.
  Fact 0.67: The table row for 1984 lists the league as NFL, the conference as NFC East, a 4th-place finish, 9 wins, 7 losses and 0 ties, with head coach Tom Landry.
  Fact 0.68: The table row for 1985 lists the league as NFL, the conference as NFC East, a 1st-place finish, 10 wins, 6 losses and 0 ties, with head coach Tom Landry.
  Fact 0.69: In 1985, the team lost the Divisional Playoffs to the Rams, 20-0.
  Fact 0.70: The table row for 1986 lists the league as NFL, the conference as NFC East, a 3rd-place finish, 7 wins, 9 losses and 0 ties, with head coach Tom Landry.
  Fact 0.71: An unlabeled season row (following 1986) lists the league as NFL, the conference as NFC East, a 4th-place finish, 7 wins, 8 losses and 0 ties, with head coach Tom Landry.
  Fact 0.72: The table row for 1988 lists the league as NFL, the conference as NFC East, a 5th-place finish, with 13 and 0 listed as its win and loss numbers, with head coach Tom Landry.
  Fact 0.73: The table row for 1989 lists the league as NFL, the conference as NFC East, a 5th-place finish, 15 and 0 as its win and loss numbers, with head coach Jimmy Johnson.
  Fact 0.74: The table row for 1990 lists the league as NFL, the conference as NFC East, a 4th-place finish, 7 wins, 9 losses and 0 ties, with head coach Jimmy Johnson.
  Fact 0.75: In 1990, Emmitt Smith won the Offensive Rookie of the Year (OROY) award.
  Fact 0.76: In 1990, Jimmy Johnson won the Coach of the Year (COY) award.
  Fact 0.77: The table row for 1991 lists the league as NFL, the conference as NFC East, a 2nd-place finish, 11 wins, 5 losses and 0 ties, with head coach Jimmy Johnson.
  Fact 0.78: In 1991, the team won the Wild Card Playoffs against the Bears, 17-13.
  Fact 0.79: In 1991, the team lost the Divisional Playoffs to the Lions, 38-6.
  Fact 0.80: The table row for 1992 lists the league as NFL, the conference as NFC East, a 1st-place finish, 13 wins and 0 losses, with head coach Jimmy Johnson.
  Fact 0.81: In 1992, the team won the Divisional Playoffs against the Eagles, 34-10.
  Fact 0.82: In 1992, the team won the Conference Championship against the 49ers, 30-20.
  Fact 0.83: In 1992, the team won Super Bowl XXVII against the Bills, 52-17.
  Fact 0.84: In 1992, Troy Aikman was named Super Bowl MVP (SB MVP).
  Fact 0.85: The table row for 1993 lists the league as NFL, the conference as NFC East, a 1st-place finish, 12 wins and 0 losses, with head coach Jimmy Johnson.
  Fact 0.86: In 1993, the team won the Divisional Playoffs against the Packers, 27-17.
  Fact 0.87: In 1993, the team won the Conference Championship against the 49ers, 38-21.
  Fact 0.88: In 1993, the team won Super Bowl XXVIII against the Bills, 30-13.
  Fact 0.89: In 1993, Emmitt Smith was named MVP and Super Bowl MVP (MVP, SB MVP).
  Fact 0.90: The table row for 1994 lists the league as NFL, the conference as NFC East, a 1st-place finish, 12 wins and 0 losses, with head coach Barry Switzer.
  Fact 0.91: In 1994, the team won the Divisional Playoffs against the Packers, 35-9.
  Fact 0.92: In 1994, the team lost the Conference Championship to the 49ers, 38-28.
  Fact 0.93: The table row for 1995 lists the league as NFL, the conference as NFC East, a 1st-place finish, 12 wins and 0 losses, with head coach Barry Switzer.
  Fact 0.94: In 1995, the team won the Divisional Playoffs against the Eagles, 30-11.
  Fact 0.95: In 1995, the team won the Conference Championship against the Packers, 38-27.
  Fact 0.96: In 1995, the team won Super Bowl XXX against the Steelers, 27-17.
  Fact 0.97: In 1995, Larry Brown was named Super Bowl MVP (SB MVP).
  Fact 0.98: An unlabeled season row (following 1995) lists the league as NFL, the conference as NFC East, a 1st-place finish, 10 wins, 6 losses and 0 ties, with head coach Barry Switzer.
  Fact 0.99: In the season row that follows 1995 with no year label, the team won the Wild Card Playoffs against the Vikings, 40-15.
  Fact 0.100: In the season row that follows 1995 with no year label, the team lost the Divisional Playoffs to the Panthers, 26-17.
  Fact 0.101: The table row for 1997 lists the league as NFL, the conference as NFC East, a 4th-place finish, 6 wins, 10 losses and 0 ties, with head coach Barry Switzer.
  Fact 0.102: The table row for 1998 lists the league as NFL, the conference as NFC East, a 1st-place finish, 10 wins, 6 losses and 0 ties, with head coach Chan Gailey.
  Fact 0.103: In 1998, the team lost the Wild Card Playoffs to the Cardinals, 20-7.
  Fact 0.104: The table row for 1999 lists the league as NFL, the conference as NFC East, a 2nd-place finish, 8 wins, 8 losses and 0 ties, with head coach Chan Gailey.
  Fact 0.105: In 1999, the team lost the Wild Card Playoffs to the Vikings, 27-10.
  Fact 0.106: The table row for 2000 lists the league as NFL, the conference as NFC East, a 4th-place finish, 5 wins, 11 losses and 0 ties, with head coach Dave Campo.
  Fact 0.107: The table row for 2001 lists the league as NFL, the conference as NFC East, a 5th-place finish, 5 wins, 11 losses and 0 ties, with head coach Dave Campo.
  Fact 0.108: The table row for 2002 lists the league as NFL, the conference as NFC East, a 4th-place finish, 5 wins, 11 losses and 0 ties, with head coach Dave Campo.
  Fact 0.109: The table row for 2003 lists the league as NFL, the conference as NFC East, a 2nd-place finish, 10 wins, 6 losses and 0 ties, with head coach Bill Parcells.
  Fact 0.110: In 2003, the team lost the Wild Card Playoffs to the Panthers, 29-10.
  Fact 0.111: An unlabeled season row (following 2003) lists the league as NFL, the conference as NFC East, a 3rd-place finish, 6 wins, 10 losses and 0 ties, with head coach Bill Parcells.
  Fact 0.112: The table row for 2005 lists the league as NFL, the conference as NFC East, a 3rd-place finish, 9 wins, 7 losses and 0 ties, with head coach Bill Parcells.
  Fact 0.113: The table row for 2006 lists the league as NFL, the conference as NFC East, a 2nd-place finish, 9 wins, 7 losses and 0 ties, with head coach Bill Parcells.
  Fact 0.114: In 2006, the team lost the Wild Card Playoffs to the Seahawks, 21-20.
  Fact 0.115: The table row for 2007 lists the league as NFL, the conference as NFC East, a 1st-place finish, 13 wins and 0 losses, with head coach Wade Phillips.
  Fact 0.116: In 2007, the team lost the Divisional Playoffs to the Giants, 21-17.
  Fact 0.117: In 2007, Greg Ellis won the Comeback Player of the Year (CBPOY) award.
  Fact 0.118: The table row for 2008 lists the league as NFL, the conference as NFC East, a 3rd-place finish, 9 wins, 7 losses and 0 ties, with head coach Wade Phillips.
  Fact 0.119: The table row for 2009 lists the league as NFL, the conference as NFC East, a 1st-place finish, 11 wins, 5 losses and 0 ties, with head coach Wade Phillips.
  Fact 0.120: In 2009, the team won the Wild Card Playoffs against the Eagles, 34-14.
  Fact 0.121: In 2009, the team lost the Divisional Playoffs to the Vikings, 34-3.
  Fact 0.122: An unlabeled season row (following 2009) lists the league as NFL, the conference as NFC East, a 3rd-place finish, 6 wins, 10 losses and 0 ties, with Wade Phillips as coach for 1 win and 7 losses and Jason Garrett as coach for 5 wins and 3 losses.
  Fact 0.123: The table row for 2011 lists the league as NFL, the conference as NFC East, a 3rd-place finish, 8 wins, 8 losses and 0 ties, with head coach Jason Garrett.
  Fact 0.124: The table row for 2012 lists the league as NFL, the conference as NFC East, a 3rd-place finish, 8 wins, 8 losses and 0 ties, with head coach Jason Garrett.
  Fact 0.125: In 2012, Jason Witten won the Walter Payton Man of the Year (WP MOY) award.
  Fact 0.126: The table row for 2013 lists the league as NFL, the conference as NFC East, a 2nd-place finish, 8 wins, 8 losses and 0 ties, with head coach Jason Garrett.
  Fact 0.127: The table row for 2014 lists the league as NFL, the conference as NFC East, a 1st-place finish, 12 wins and 0 losses, with head coach Jason Garrett.
  Fact 0.128: In 2014, the team won the Wild Card Playoffs against the Lions, 24-20.
  Fact 0.129: In 2014, the team lost the Divisional Playoffs to the Packers, 26-21.
  Fact 0.130: In 2014, DeMarco Murray won the Offensive Player of the Year (OPOY) award.
  Fact 0.131: The table row for 2015 lists the league as NFL, the conference as NFC East, a 4th-place finish, 12 wins and 0 losses, with head coach Jason Garrett.
  Fact 0.132: The table row for 2016 lists the league as NFL, the conference as NFC East, a 1st-place finish, 13 wins and 0 losses, with head coach Jason Garrett.
  Fact 0.133: In 2016, the team lost the Divisional Playoffs to the Packers, 34-31.
  Fact 0.134: In 2016, Dak Prescott won the Offensive Rookie of the Year (OROY) award.
  Fact 0.135: In 2016, Jason Garrett won the Coach of the Year (COY) award.
  Fact 0.136: The table row for 2017 lists the league as NFL, the conference as NFC East, a 2nd-place finish, 9 wins, 7 losses and 0 ties, with head coach Jason Garrett.
  Fact 0.137: The table's total row lists 502 wins, 374 losses and 6 ties.
  Fact 0.138: The all-time regular season record (1960-2017) is listed as 34 wins, 27 losses and 0 ties.
  Fact 0.139: The all-time postseason record (1960-2017) is listed as 536 wins, 401 losses and 6 ties.
  Fact 0.140: The all-time regular season and postseason record (1960-2017) is listed alongside 5 NFL Championships, 10 Conference Championships and 22 Divisional Championships.

Retrieved items:
<item 1>
List of Dallas Cowboys seasons
Jump up ^ At the end of the 1991 season , the Cowboys and the Bears finished the season with identical 11 -- 5 records . Using the NFL 's tie - breaking
procedures , Chicago was the first NFC Wild Card based on better conference record than Dallas . Jump up ^ At the end of the 1996 season , the Cowboys and the
Eagles finished the season with identical 10 -- 6 records . Using the NFL 's tie - breaking procedures , Dallas finished ahead of Philadelphia in the NFC East
based on better record against common opponents . Jump up ^ At the end of the 1999 season , the Cowboys , Lions , and the Panthers finished the season with
identical 8 -- 8 records . Using the NFL 's tie - breaking procedures , Dallas was the second NFC Wild Card based on a better record than Detroit against common
opponents and a better conference record than Carolina . Jump up ^ At the end of the 2009 season , the Cowboys and the Eagles finished with identical 11 -- 5
records . Using the NFL 's tie - breaking procedures , Dallas finished ahead of Philadelphia in the NFC East based on better head - to - head record .
</item 1>

<item 2>
List of Dallas Cowboys seasons
Conference Playoffs ( Browns ) 38 -- 14 Calvin Hill ( OROY ) Tom Landry 1970 1970 NFL NFC East 1st 10 0 Won Divisional Playoffs ( Lions ) 5 -- 0 Won Conference
Championship ( 49ers ) 17 -- 10 Lost Super Bowl V ( Colts ) 16 -- 13 Chuck Howley ( SB MVP ) Tom Landry 1971 1971 NFL NFC East 1st 11 0 Won Divisional Playoffs
( Vikings ) 20 -- 12 Won Conference Championship ( 49ers ) 14 -- 3 Won Super Bowl VI ( 1 ) ( Dolphins ) 24 -- 3 Roger Staubach ( SB MVP ) Tom Landry 1972 1972
NFL NFC East 2nd 10 0 Won Divisional Playoffs ( 49ers ) 30 -- 28 Lost Conference Championship ( Redskins ) 26 -- 3 Tom Landry 1973 1973 NFL NFC East 1st 10 0
Won Divisional Playoffs ( Rams ) 27 -- 26 Lost Conference Championship ( Vikings ) 27 -- 10 Tom Landry NFL NFC East 3rd 8
</item 2>

<item 3>
List of Dallas Cowboys seasons
Pro football reference.com . Retrieved April 14 , 2012 . `` Dallas Cowboys Live -- Dallas Cowboys '' . cowboysgames.net . Retrieved July 1 , 2016 . Dallas
Cowboys Founded in 1960 Based in Arlington , Texas Headquartered in Frisco , Texas Franchise Franchise History Coaches Players Seasons Expansion draft Draft
history Starting quarterbacks First - round draft picks The Ford Center at The Star Stadiums Cotton Bowl Texas Stadium AT&T Stadium Culture NFL on Thanksgiving
Day America 's Team Cheerleaders Doomsday Defense Crazy Ray Rowdy Jerry Jones Black Sunday ( film ) King of the Hill Lore Tom Landry Tex Schramm Captain
Comeback Ice Bowl Hail Mary The Catch Herschel Walker trade Dirty Dozen Ring of Honor Bounty Bowl series Rivalries New York Giants Philadelphia Eagles
Washington Redskins Green Bay Packers San Francisco 49ers Pittsburgh Steelers Houston Oilers / Texans Division championships ( 23 ) 1967 1968 1969 1970 1971
1972 1973 1976 1977 1978 1979 1981 1985 1992 1993 1994 1995 1998 2007
</item 3>

<item 4>
List of Dallas Cowboys seasons
1992 1993 1994 1995 1998 2007 2009 2014 2016 Conference championships ( 10 ) 1966 1967 1970 1971 1977 1978 1992 1993 1995 League Championships ( 5 ) 1971 ( VI )
1977 ( XII ) 1992 ( XXVII ) 1993 ( XXVIII ) 1995 ( XXX ) Media Broadcasters Radio network KRLD - FM Brad Sham Babe Laufenberg Current league affiliations League
: National Football League Conference : National Football Conference Division : East Division Seasons ( 58 ) 1960 1961 1962 1963 1964 1965 1966 1967 1968 1969
1970 1971 1972 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000
</item 4>

<item 5>
List of Dallas Cowboys seasons
Also , they did not have a single winning record in this period . Between 1986 and 1990 the Cowboys had losing records in each season as veteran coach Landry
retired and the team was radically overhauled , with the low point being the NFL 's second 15 - loss season ( after the 1980 Saints ) in 1989 . After losing a
Divisional playoff Game in 1996 , the Cowboys between 1997 and 2008 lost five consecutive playoff games , one after a franchise - record 13 -- 3 season in 2007
, during which most predicted the Cowboys would break this streak . This streak finally came to an end when the Cowboys finally beat their bitter rival , the
Philadelphia Eagles 34 -- 14 after an 11 -- 5 season in 2009 . Seasons ( edit ) NFL Champions ( 1920 -- 1969 ) Super Bowl Champions ( 1970 -- present )
Conference Champions Division Champions Wild Card Berth Season Team League Conference Division Regular season Postseason Results Awards Head coaches Finish Wins
Losses Ties 1960 1960 NFL Western 7th 0 11 Tom Landry 1961 1961 NFL Eastern
</item 5>

<item 6>
List of Dallas Cowboys seasons
0 Lost Super Bowl XIII ( Steelers ) 35 -- 31 Tom Landry 1979 1979 NFL NFC East 1st 11 5 0 Lost Divisional Playoffs ( Rams ) 21 -- 19 Tom Landry 1980 1980 NFL
NFC East 2nd 12 0 Won Wild Card Playoffs ( Rams ) 34 -- 17 Won Divisional Playoffs ( Falcons ) 30 -- 27 Lost Conference Championship ( Eagles ) 20 -- 7 Tom
Landry 1981 1981 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Buccaneers ) 38 -- 0 Lost Conference Championship ( 49ers ) 28 -- 27 Tom Landry 1982 1982 NFL
NFC 2nd 6 0 Won Wild Card Playoffs ( Buccaneers ) 30 -- 17 Won Divisional Playoffs ( Packers ) 37 -- 26 Lost Conference Championship ( Redskins ) 31 -- 17 Tom
Landry NFL NFC East 2nd 12 0 Lost Wild Card Playoffs ( Rams ) 24 -- 17 Tom Landry 1984 1984 NFL NFC East 4th 9 7
</item 6>

<item 7>
List of Dallas Cowboys seasons
East 3rd 6 10 0 Bill Parcells 2005 2005 NFL NFC East 3rd 9 7 0 Bill Parcells 2006 2006 NFL NFC East 2nd 9 7 0 Lost Wild Card Playoffs ( Seahawks ) 21 -- 20 Bill
Parcells 2007 2007 NFL NFC East 1st 13 0 Lost Divisional Playoffs ( Giants ) 21 -- 17 Greg Ellis ( CBPOY ) Wade Phillips 2008 2008 NFL NFC East 3rd 9 7 0 Wade
Phillips 2009 2009 NFL NFC East 1st 11 5 0 Won Wild Card Playoffs ( Eagles ) 34 -- 14 Lost Divisional Playoffs ( Vikings ) 34 -- 3 Wade Phillips NFL NFC East
3rd 6 10 0 Wade Phillips ( 1 -- 7 ) Jason Garrett ( 5 -- 3 ) 2011 2011 NFL NFC East 3rd 8 8 0 Jason Garrett 2012 2012 NFL NFC East 3rd 8 8 0 Jason Witten ( WP
MOY ) Jason
</item 7>

<item 8>
List of Dallas Cowboys seasons
NFC East 3rd 8 8 0 Jason Witten ( WP MOY ) Jason Garrett 2013 2013 NFL NFC East 2nd 8 8 0 Jason Garrett 2014 2014 NFL NFC East 1st 12 0 Won Wild Card Playoffs (
Lions ) 24 -- 20 Lost Divisional Playoffs ( Packers ) 26 -- 21 DeMarco Murray ( OPOY ) Jason Garrett 2015 2015 NFL NFC East 4th 12 0 Jason Garrett 2016 2016 NFL
NFC East 1st 13 0 Lost Divisional Playoffs ( Packers ) 34 -- 31 Dak Prescott ( OROY ) Jason Garrett ( COY ) Jason Garrett 2017 2017 NFL NFC East 2nd 9 7 0 Jason
Garrett Total 502 374 6 All - time regular season record ( 1960 -- 2017 ) 34 27 0 All - time postseason record ( 1960 -- 2017 ) 536 401 6 All - time regular
season and postseason record ( 1960 -- 2017 ) 5 NFL Championships , 10 Conference Championships ,
</item 8>

<item 9>
List of Dallas Cowboys seasons
They also played in and lost Super Bowl V , X , and XIII . The franchise has experienced two major periods of continued success in their history . The first
period of success came from 1966 -- 1985 when the Cowboys played in the postseason 18 times . During this period , they played in two NFL Championships and five
Super Bowls , winning two of them , winning a total of 20 playoff games . The second period of success was between 1991 -- 1996 when the Cowboys captured five
straight NFC East Division titles and won three Super Bowls going 11 -- 2 in the postseason . The Cowboys have also experienced failure in their history . The
most notable period of failure was from their 1960 inaugural season to 1965 , during which the Cowboys did not have a single postseason appearance . They did
not win a single game during their first season , compiling an 0 -- 11 -- 1 record that is still the worst in franchise history . Also , they did not have a
single winning record in this period .
</item 9>

<item 10>
List of Dallas Cowboys seasons
Playoffs ( Eagles ) 34 -- 10 Won Conference Championship ( 49ers ) 30 -- 20 Won Super Bowl XXVII ( 3 ) ( Bills ) 52 -- 17 Troy Aikman ( SB MVP ) Jimmy Johnson
1993 1993 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Packers ) 27 -- 17 Won Conference Championship ( 49ers ) 38 -- 21 Won Super Bowl XXVIII ( 4 ) ( Bills
) 30 -- 13 Emmitt Smith ( MVP , SB MVP ) Jimmy Johnson 1994 1994 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Packers ) 35 -- 9 Lost Conference Championship
( 49ers ) 38 -- 28 Barry Switzer 1995 1995 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Eagles ) 30 -- 11 Won Conference Championship ( Packers ) 38 -- 27
Won Super Bowl XXX ( 5 ) ( Steelers ) 27 -- 17 Larry Brown ( SB MVP ) Barry Switzer NFL NFC East 1st 10 6 0 Won Wild Card Playoffs
</item 10>
=== END ITEM id=bd68763fe768daef ===

=== ITEM id=16a90afff3d6b0a4 ===
Gold sentences and facts:
Sentence 0: Sinéad ( / ʃɪˈneɪd / shi - NADE ; Irish pronunciation : ( ˈʃɪnjeːd̪ɣ ) or ( ʃɪˈnjeːd̪ɣ ) ) , is an Irish feminine name . It is derived from the French Jeanette , which is cognate to the English Janet , itself a feminine form of the Hebrew Yohannan , `` God forgave / God gratified '' . In English , Sinéad is also commonly spelled Sinead . The name is generally translated into English as either Jane or Jennifer , or as the female version of the Scottish name Jean .
  Fact 0.0: Sinéad is an Irish feminine name.
  Fact 0.1: Sinéad is pronounced /ʃɪˈneɪd/, shi-NADE, in English.
  Fact 0.2: Sinéad has an Irish pronunciation of /ˈʃɪnjeːd̪ɣ/ or /ʃɪˈnjeːd̪ɣ/.
  Fact 0.3: Sinéad is derived from the French name Jeanette.
  Fact 0.4: Jeanette is cognate to the English name Janet.
  Fact 0.5: Janet is itself a feminine form of the Hebrew name Yohannan.
  Fact 0.6: Yohannan means 'God forgave' or 'God gratified'.
  Fact 0.7: Sinéad is also commonly spelled Sinead in English.
  Fact 0.8: The name Sinéad is generally translated into English as Jane or Jennifer.
  Fact 0.9: The name Sinéad is generally translated into English as the female version of the Scottish name Jean.

Retrieved items:
<item 1>
Sing (2016 American film)
In Eddie 's Life Coach , Eddie 's mother sets Eddie up for a digital training seminar where he will be assigned to a dachshund named Garry `` The Winner ''
Wishman . Reception ( edit ) Box office ( edit ) Sing grossed $270.3 million in the United States and Canada , and $363.8 million in other territories , for a
worldwide total of $634.1 million , against a production budget of $75 million . Deadline.com calculated the net profit of the film to be $194.2 million , when
factoring together all expenses and revenue for the film , making it the 7th most profitable release of 2016 . In North America , the film opened alongside
Passengers and Assassin 's Creed , and was expected to gross around $70 million from 4,022 theaters over its first six days of release . The film made $1.7
million during its Tuesday night previews . It went on to gross $35.2 million in its opening weekend ( a six - day total of $75.5 million ) , finishing second
at the box office behind Rogue One : A Star Wars Story , which was in its second week .
</item 1>

<item 2>
List of The Seven Deadly Sins episodes
`` A Little Girl 's Dream '' `` Shōjo no Yume '' ( 少女 の 夢 ) October 26 , 2014 After Diane throws Gilthunder out of the forest , Meliodas , Elizabeth , Hawk and
Diane head toward Baste Dungeon , where Ban , the Fox 's Sin of Greed , is imprisoned . On the way there , they decide to pass by Dalmary Town , where a doctor
named Dana treats Meliodas with some medicine for his injuries . Diane and Elizabeth both show care for Meliodas , but they envy each other due to their
opposites in strength and size . The town is suddenly attacked by insects controlled by Friesia , a Holy Knight belonging to the infamous Weird Fangs , but the
insects are quickly destroyed by Diane , who makes her way to Baste Dungeon . Dana unexpectedly reveals to Elizabeth that the medicine is a deadly poison ,
while Golgius appears out of the blue to escort Elizabeth back to the Kingdom of Liones . Meanwhile , Ban escapes from his cell , but Jericho fails to subdue
him .
</item 2>

<item 3>
Republic of Doyle
She appeared briefly in season four . Sloan Daniels ( season 5 - season 6 ) - Initially believed to be Jake 's sixteen - year - old daughter that he had with
high school flame Ellen Daniels , Sloan spent her time in group homes before meeting the Doyles . In `` Whistleblower '' her half - sister arrives and reveals
to the Doyles that she is not Jake 's daughter after all and was simply conning them . She is responsible for bankrupting the Doyles , and eventually attempts
to turn herself in to the police to make things right before Jake stops her . She leaves to go to Gander to live with her aunt . Kevin Crocker ( guest starring
in seasons 2 , 4 and 5 ) - Jake 's former partner on the force , and Tinny 's biological father . Crocker was dismissed from the force for the presumed murder
of a call girl , and has been on the run ever since . In Season Four he discovers that he is Tinny 's father , much to Jake 's initial dismay .
</item 3>

<item 4>
I before E except after C
In the Great Vowel Shift , sounds ( eː ) and ( ɛː ) were raised to ( iː ) and ( eː ) respectively , with the latter subsequently becoming the diphthong ( eɪ ) .
Exceptionally , words in - ceive and their derivatives evolved from ( eː ) to ( iː ) rather than ( eɪ ) . History of the mnemonic ( edit ) The mnemonic ( in its
short form ) is found as early as 1866 , as a footnote in Manual of English Spelling , edited by schools inspector James Stuart Laurie from the work of a
Tavistock schoolmaster named Marshall . Michael Quinion surmises the rhyme was already established before this date . An 1834 manual states a similar rule in
prose ; others in 1855 and 1862 use different rhymes . Many textbooks from the 1870s on use the same rhyme as Laurie 's book .
</item 4>

<item 5>
Sinéad
Sinéad - wikipedia Sinéad Jump to : navigation , search Sinéad ( / ʃɪˈneɪd / shi - NADE ; Irish pronunciation : ( ˈʃɪnjeːd̪ɣ ) or ( ʃɪˈnjeːd̪ɣ ) ) , is an Irish
feminine name . It is derived from the French Jeanette , which is cognate to the English Janet , itself a feminine form of the Hebrew Yohannan , `` God forgave
/ God gratified '' . In English , Sinéad is also commonly spelled Sinead . The name is generally translated into English as either Jane or Jennifer , or as the
female version of the Scottish name Jean . Sinéad may refer to : Contents ( hide ) 1 People 2 Fiction 3 See also 4 References People ( edit ) Sports Sinéad
Cahalan , camogie player Sinead Jennings , rower Sinead Kerr , ice dancer Sinéad Millea , former camogie player Sinead Miller , cyclist Sinead Russell , Olympic
Swimmer Music `` Sinéad '' ,
</item 5>

<item 6>
DNA
Sense and antisense Further information : Sense ( molecular biology ) A DNA sequence is called `` sense '' if its sequence is the same as that of a messenger
RNA copy that is translated into protein . The sequence on the opposite strand is called the `` antisense '' sequence . Both sense and antisense sequences can
exist on different parts of the same strand of DNA ( i.e. both strands can contain both sense and antisense sequences ) . In both prokaryotes and eukaryotes ,
antisense RNA sequences are produced , but the functions of these RNAs are not entirely clear . One proposal is that antisense RNAs are involved in regulating
gene expression through RNA - RNA base pairing . A few DNA sequences in prokaryotes and eukaryotes , and more in plasmids and viruses , blur the distinction
between sense and antisense strands by having overlapping genes . In these cases , some DNA sequences do double duty , encoding one protein when read along one
strand , and a second protein when read in the opposite direction along the other strand .
</item 6>

<item 7>
I before E except after C
You can help by expanding it with reliably sourced entries . / aɪ / PRICE eider , either * , einsteinium , feisty , gneiss , heigh - ho * , height , heist ,
kaleidoscope , leitmotiv , neither * , Rottweiler , seismic , sleight , stein , zeitgeist . ( This sound may also be spelled ie , but only at the end of a
morpheme as in die , pies , cried . ) / ɪ / or / ə / ( see weak - vowel merger ) counterfeit , foreign , forfeit , reveille * , sovereign , surfeit / ɛ / DRESS
heifer , leisure * , nonpareil * , peignoir * . ( This sound is spelled ie in the word friend . ) / æ / TRAP reveille * / ɜ / NURSE O'Beirne e and i in separate
segments ( and often separate syllables or morphemes ) Prefixes de - or re - before words starting with i ( deindustrialize , reignite , etc . )
</item 7>

<item 8>
Sing (2016 American film)
The animation was created entirely in France by Illumination MacGuff . Soundtrack ( edit ) Main article : Sing : Original Motion Picture Soundtrack A soundtrack
album for the film was released on December 21 , 2016 . Release ( edit ) The almost complete film was screened as a work in progress beginning September 11 ,
2016 at the Toronto International Film Festival . Universal Studios released the film on December 21 , 2016 . Home Media ( edit ) Sing was released on Blu - ray
, Blu - ray 3D , Ultra HD Blu - ray and DVD on March 21 , 2017 . It includes three short films : Gunter Babysits , Love at First Sight , and Eddie 's Life Coach
. In Gunter Babysits , Gunter offers to watch over Rosita and Norman 's piglets while they are away as he works to prove himself to be a good babysitter . In
Love at First Sight , Johnny sets Miss Crawly up with an online dating website where she manages to score a date with a lizard named Herman .
</item 8>

<item 9>
Sinéad
Stíofán Téodóir Uinseann See also Goidelic languages Irish language Scottish Gaelic language Manx language Irish name List of Scottish Gaelic given names
Scottish Gaelic name Irish genealogy This page or section lists people that share the same given name . If an internal link led you here , you may wish to
change that link to point directly to the intended article . Retrieved from `` https://en.wikipedia.org/w/index.php?title= Sinéad&oldid = 792745813 ''
Categories : Given names Irish feminine given names Irish - language feminine given names Hidden categories : All set index articles Talk Contents About
Wikipedia Čeština Deutsch Español Français Italiano 日本 語 Edit links This page was last edited on 28 July 2017 , at 11 : 52 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
I before E except after C
Mark Wainwright writes `` There are many exceptions in Scots , so speakers with a large Scots vocabulary may as well give up on this rule . '' Other exceptions
: / iː / FLEECE either * , heinous * , inveigle * , keister , leisure * , monteith , neither * , obeisance * , seize , seizin , sheikh * , teiid / ɪər / NEAR
madeira , weir , weird . ( This sound may also be spelled ier , as in pierce . ) With the `` long a '' vowel ( edit ) There are many words where ei , not
preceded by c , represents the vowel of FACE ( / eɪ / ) . There are a few where eir , not preceded by c , represents the vowel of SQUARE ( / ɛər / ) . These
groups of words are exceptions only to the basic form of the rhyme ; they are excluded from both of the common restricted forms .
</item 10>

<item 11>
Sing (2016 American film)
Shy teenage elephant Meena fails her audition out of stage fright , while Ash 's boyfriend Lance is dismissed from the contest . Rosita is paired with another
contestant , an exuberant pig named Gunter , for a dance routine . Although Buster discovers the flyers show a prize of $100,000 ( money he does not have ) , he
remains optimistic . Buster convinces Eddie to arrange a visit with Eddie 's grandmother , former opera singer and theater actress Nana Noodleman , to persuade
her to sponsor the prize money . She is hesitant to contribute but agrees to see a private screening of the show . Encouraged by her grandfather , Meena tries
to ask Buster for another chance , but becomes his stage hand instead . When one of the acts quits , and another is injured , Meena is added as an act . The
performers ' individual problems begin to hinder rehearsals : Rosita flounders in her dance routine with Gunter , after having been distracted by her parenting
duties that have fallen into disarray .
</item 11>

<item 12>
Sinéad
cyclist Sinead Russell , Olympic Swimmer Music `` Sinéad '' , a song by Within Temptation from their album The Unforgiving , and the name of a character in the
album 's tie - in comic book Sinead Harnett , singer / songwriter Sinéad Lohan , singer / songwriter Sinéad Madden , singer / songwriter Sinéad Mulvey , singer
, air hostess Sinéad O'Carroll , singer with Irish pop band B * Witched Sinéad O'Connor , singer / songwriter Sinéad Quinn , recording artist , reality show
contestant Film and television Sinéad Cusack , actress Sinead Desmond , TV presenter Sinead Keenan , actress Sinead Matthews , actress Sinéad Moynihan , model
and actress Sinéad Noonan , model and actress Other Sinéad de Valera , children 's book author Sinéad Morrissey , poet Sinéad Ní Loideáin , presenter Sinéad Ní
Neachtain , magazine editor Sinéad Sheppard , dancer Fiction ( edit ) Sinead O'Connor ( Hollyoaks ) , a character on the TV series Hollyoaks ,
</item 12>

<item 13>
List of The Seven Deadly Sins episodes
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 13>

<item 14>
Passengers of the RMS Titanic
Neal 27 Convoy , Donegal , Ireland England Southampton Philadelphia , Pennsylvania , US McNamee , Mrs. Eileen ( née O'Leary ) 19 Salisbury , Wiltshire England
Southampton Philadelphia , Pennsylvania , US 53 McNeill , Miss Bridget 27 Trien , Roscommon Ireland Queenstown New York City Meanwell , Mrs. Mary Ann 63
Eastbourne , East Sussex England Southampton New York City Meehan , Mr. John 22 Currowhunane , Sligo Ireland Queenstown Patterson , New Jersey , US Meek , Mrs.
Anna `` Annie '' Louise Rowley 31 Penarth , Glamorgan Wales Southampton New York City Meanie , Miss Beanie The 6 London , England England Southampton Everett ,
Washington , USA 14 Meanie , Miss Maliza Mae ( née Jones ) 24 London , England England Southampton Everett , Washington , USA 14 Meo - Martino , Mr. Alfonzo 48
Bournemouth , Dorset England Southampton Washington , D.C. US 201 Mernagh , Mr.
</item 14>

<item 15>
I before E except after C
Less strict interpretations admit as exceptions those words where eir , not preceded by c , represents the vowel of NEAR ( / ɪər / ) . Some categories of
exception : Many proper names , often because they are adopted from other languages . Fowler says the rule `` is useless with proper names '' ; Carney says ``
As one might expect of any rule , there are likely to be even more exceptions in names , many of which are Scottish '' : forenames and surnames Keith , Neil ,
Sheila , Stein , etc . placenames Leith , Keighley , Rheims , Raleigh , etc . Eid in the names of Muslim holidays ( Eid ul - Fitr , Eid al - Adha , etc . )
others like Cassiopeia Chemical names ending in - ein or - eine ( caffeine , casein , codeine , phthalein , protein , etc . ) . Here - ein ( e ) was originally
pronounced as two syllables / iː. ɪn / Scottish English words ( deil , deid , weill , etc . )
</item 15>

<item 16>
I before E except after C
/ eɪ / FACE With eigh spelling : eight , freight , heigh - ho * , inveigh , neigh , neighbo ( u ) r , sleigh , weigh Others : abseil , beige , capoeira ,
cleidoic , deign , dreidel , feign , feint , geisha , glei , greige , greisen , heinous * , inveigle * , nonpareil * , obeisance * , peignoir * , reign , rein ,
seiche , seidel , seine , sheikh * , skein , surveillance , veil , vein . ( While Carney says this sound is never spelled ie , the last vowel in lingerie * is
often the FACE vowel . ) . / ɛər / SQUARE heir , their . ( This sound is never spelled ier ) With other sounds ( edit ) These are exceptions to the basic and ``
long a '' versions of the rhyme , but not to the `` long e '' version . This is a dynamic list and may never be able to satisfy particular standards for
completeness . You can help by expanding it with reliably sourced entries .
</item 16>

<item 17>
Sinéad
Liam Maghnus Raghnall Risteárd Roibeárd Séarlas Somhairle Tiobóid Tormond Ualtar Ùisdean Bible - derived masculine names Abracham Adhamh Árón Biniáimin Daibhí
Dainéal Eafráim Gaibrial Íosac Maitiú Maois Mícheál ( Maidhc ) Nóe Seán Séamus Seosamh Síomón Solamh Tomás Bible - derived feminine names Abigeál Ánna Eábha
Eilís Léá Madailéin Máire Mallaidh Náoimí Ráichéal Ríobhca Rút Sinéad Siobhán Seacailín Seosaimhín Latin / Greek - derived masculine names Aindréas Antóin
Críostóir Damhnaic Pádraig Proinsias Giolla Críost Gréagóir Labhrás León Máirtín Nioclás Nollaig Peadar Pilib Pól Seoirse Stíofán Téodóir Uinseann See also
Goidelic languages
</item 17>

<item 18>
Sing (2016 American film)
Accolades ( edit ) List of awards and nominations Award Date of ceremony Recipient ( s ) Result Ref ( s ) AARP Annual Movies for Grownups Awards February 6 ,
2017 Best Movie for Grownups who Refuse to Grow Up Sing Nominated Annie Awards February 4 , 2017 Outstanding Achievement , Music in an Animated Feature
Production Joby Talbot Golden Globe Awards January 8 , 2017 Best Animated Feature Film Sing Best Original Song `` Faith '' -- Ryan Tedder , Stevie Wonder and
Francis Farewell Starlite Hollywood Music in Media Awards November 17 , 2016 Best Song -- Animated Film Best Soundtrack Album Sing : Original Motion Picture
Soundtrack Outstanding Music Supervision -- Film Jojo Villanueva Won Nickelodeon Kids ' Choice Awards March 11 , 2017 Favorite Animated Movie Sing Nominated
Favorite Voice From an Animated Movie Reese Witherspoon Most Wanted Pet Favorite Soundtrack Sing Saturn Awards June 28 , 2017 Best Animated Film Nominated
Sequel ( edit ) Universal and Illumination have announced plans for a sequel , tentatively titled Sing 2 , slated for December 25 , 2020 .
</item 18>

<item 19>
Sinéad
Lughaidh Muircheartach Muiredach Muirgheas Murchadh Niall Oisín Rían Rónán Ruairí Searbhreathach Tadhg Toirdelbach Native feminine names Aíbinn Aifric Áine
Aisling Aoife Barrdhubh Bébinn Bríd Cacht Caoimhe Ciara Clíona Clodagh Cobhlaith Dearbhail Dearbhfhorghaill Deirbhile Deirdre Dubhchobhlaigh Eithne Éadaoin
Feidhelm Fíona Fionnuala Forbflaith Fíneamhain Gormflaith Gráinne Íde Lasairfhíona Meabh Mór Muirgheal Muirenn Niamh Nuala Órlaith Sadhbh Saoirse Síthmaith
Sláine Sorcha Úna Germanic - derived masculine names Amhlaoibh Annraoi Dubhghall Éamonn Gearóid Gofraid Ímar Lachlann Liam Maghnus Raghnall Risteárd Roibeárd
Séarlas
</item 19>

<item 20>
Sinéad
a character on the TV series Hollyoaks , played by Stephanie Davis Sinead Starling is a fictional character from The 39 Clues . Sinéad Ní Shúilleabháin , a
fictional character in The Wind That Shakes the Barley See also ( edit ) Siobhán , feminine Irish - language name ultimately derived from the same Hebrew name
References ( edit ) ( hide ) Gaelic given names Native masculine names Aodh Aodhán Aonghus Art Breandán Breasal Brian Cailean Cainnech Caoimhín Cathal Cearbhall
Cian Cianán Ciarán Cinnéididh Colm Conall Conán Conchobhar Cormac Criofan Dáire Déaglán Diarmaid Domhnall Donn Donnchadh Eachann Éibhear Eochaidh Eóghan
Fearghal Fearghus Féilim Fiach Fínghin Fionn Fionnbharr Fionnlagh Fionntán Flann Garaidh Iarlaith Lorcan Lughaidh Muircheartach Muiredach Muirgheas Murchadh
</item 20>
=== END ITEM id=16a90afff3d6b0a4 ===

=== ITEM id=1a54b9673ac14279 ===
Gold sentences and facts:
Sentence 0: Spain : 430 France : 128 Italy : 104 Russia : 100 Portugal : 87 Germany : 77 United Kingdom : 64 Poland : 47 Greece : 46 Turkey : 41 Belgium : 31 Netherlands : 28 Romania : 24 Switzerland : 20 Austria : 14 Sweden : 12 Croatia : 10 Ireland : 9 Ukraine : 9 Hungary : 8 Bulgaria : 6 Cyprus : 6 Czech Republic : 6 Finland : 5 Lithuania : 5 Norway : 5 Serbia : 5 Slovenia : 5 Denmark : 4 Latvia : 4 Estonia : 3 Azerbaijan : 3 Bosnia and Herzegovina : 3 Georgia : 3 Luxembourg : 3 Slovakia : 3 Armenia : 2 Albania : 1 Andorra : 1 Belarus : 1 Iceland : 1 Macedonia : 1 Malta : 1 Monaco : 1 Montenegro : 1
  Fact 0.0: Spain is listed with the value 430.
  Fact 0.1: France is listed with the value 128.
  Fact 0.2: Italy is listed with the value 104.
  Fact 0.3: Russia is listed with the value 100.
  Fact 0.4: Portugal is listed with the value 87.
  Fact 0.5: Germany is listed with the value 77.
  Fact 0.6: United Kingdom is listed with the value 64.
  Fact 0.7: Poland is listed with the value 47.
  Fact 0.8: Greece is listed with the value 46.
  Fact 0.9: Turkey is listed with the value 41.
  Fact 0.10: Belgium is listed with the value 31.
  Fact 0.11: Netherlands is listed with the value 28.
  Fact 0.12: Romania is listed with the value 24.
  Fact 0.13: Switzerland is listed with the value 20.
  Fact 0.14: Austria is listed with the value 14.
  Fact 0.15: Sweden is listed with the value 12.
  Fact 0.16: Croatia is listed with the value 10.
  Fact 0.17: Ireland is listed with the value 9.
  Fact 0.18: Ukraine is listed with the value 9.
  Fact 0.19: Hungary is listed with the value 8.
  Fact 0.20: Bulgaria is listed with the value 6.
  Fact 0.21: Cyprus is listed with the value 6.
  Fact 0.22: Czech Republic is listed with the value 6.
  Fact 0.23: Finland is listed with the value 5.
  Fact 0.24: Lithuania is listed with the value 5.
  Fact 0.25: Norway is listed with the value 5.
  Fact 0.26: Serbia is listed with the value 5.
  Fact 0.27: Slovenia is listed with the value 5.
  Fact 0.28: Denmark is listed with the value 4.
  Fact 0.29: Latvia is listed with the value 4.
  Fact 0.30: Estonia is listed with the value 3.
  Fact 0.31: Azerbaijan is listed with the value 3.
  Fact 0.32: Bosnia and Herzegovina is listed with the value 3.
  Fact 0.33: Georgia is listed with the value 3.
  Fact 0.34: Luxembourg is listed with the value 3.
  Fact 0.35: Slovakia is listed with the value 3.
  Fact 0.36: Armenia is listed with the value 2.
  Fact 0.37: Albania is listed with the value 1.
  Fact 0.38: Andorra is listed with the value 1.
  Fact 0.39: Belarus is listed with the value 1.
  Fact 0.40: Iceland is listed with the value 1.
  Fact 0.41: Macedonia is listed with the value 1.
  Fact 0.42: Malta is listed with the value 1.
  Fact 0.43: Monaco is listed with the value 1.
  Fact 0.44: Montenegro is listed with the value 1.
Sentence 1: United Kingdom : 64
  Fact 1.0: United Kingdom is listed with the value 64.
Sentence 2: Africa South Africa : 9 Egypt : 5 Morocco : 4 Tunisia : 3 Algeria : 1 Americas United States : 85 Mexico : 84 Brazil : 56 Canada : 32 Colombia : 14 Argentina : 10 Chile : 9 Venezuela : 8 Peru : 4 Puerto Rico : 4 Dominican Republic : 3 Guatemala : 3 Panama : 3 Costa Rica : 2 Ecuador : 2 El Salvador : 2 Honduras : 2 Uruguay : 2 Aruba : 1 Nicaragua : 1 Paraguay : 1 Asia China : 200 Japan : 99 South Korea : 43 Saudi Arabia : 39 Israel : 24 India : 20 Indonesia : 17 Hong Kong : 14 Thailand : 11 United Arab Emirates : 11 Malaysia : 10 Singapore : 9 Taiwan : 9 Philippines : 8 Lebanon : 7 Kazakhstan : 5 Kuwait : 5 Qatar : 5 Jordan : 3 Bahrain : 2 Macau : 2 Oman : 1 Vietnam : 1 Europe Spain : 430 France : 128 Italy : 104 Russia : 100 Portugal : 87 Germany : 77 United Kingdom : 64 Poland : 47 Greece : 46 Turkey : 41 Belgium : 31 Netherlands : 28 Romania : 24 Switzerland : 20 Austria : 14 Sweden : 12 Croatia : 10 Ireland : 9 Ukraine : 9 Hungary : 8 Bulgaria : 6 Cyprus : 6 Czech Republic : 6 Finland : 5 Lithuania : 5 Norway : 5 Serbia : 5 Slovenia : 5 Denmark : 4 Latvia : 4 Estonia : 3 Azerbaijan : 3 Bosnia and Herzegovina : 3 Georgia : 3 Luxembourg : 3 Slovakia : 3 Armenia : 2 Albania : 1 Andorra : 1 Belarus : 1 Iceland : 1 Macedonia : 1 Malta : 1 Monaco : 1 Montenegro : 1 Oceania Australia : 19 New Zealand : 1
  Fact 2.0: South Africa is listed under Africa with the value 9.
  Fact 2.1: Egypt is listed under Africa with the value 5.
  Fact 2.2: Morocco is listed under Africa with the value 4.
  Fact 2.3: Tunisia is listed under Africa with the value 3.
  Fact 2.4: Algeria is listed under Africa with the value 1.
  Fact 2.5: United States is listed under Americas with the value 85.
  Fact 2.6: Mexico is listed under Americas with the value 84.
  Fact 2.7: Brazil is listed under Americas with the value 56.
  Fact 2.8: Canada is listed under Americas with the value 32.
  Fact 2.9: Colombia is listed under Americas with the value 14.
  Fact 2.10: Argentina is listed under Americas with the value 10.
  Fact 2.11: Chile is listed under Americas with the value 9.
  Fact 2.12: Venezuela is listed under Americas with the value 8.
  Fact 2.13: Peru is listed under Americas with the value 4.
  Fact 2.14: Puerto Rico is listed under Americas with the value 4.
  Fact 2.15: Dominican Republic is listed under Americas with the value 3.
  Fact 2.16: Guatemala is listed under Americas with the value 3.
  Fact 2.17: Panama is listed under Americas with the value 3.
  Fact 2.18: Costa Rica is listed under Americas with the value 2.
  Fact 2.19: Ecuador is listed under Americas with the value 2.
  Fact 2.20: El Salvador is listed under Americas with the value 2.
  Fact 2.21: Honduras is listed under Americas with the value 2.
  Fact 2.22: Uruguay is listed under Americas with the value 2.
  Fact 2.23: Aruba is listed under Americas with the value 1.
  Fact 2.24: Nicaragua is listed under Americas with the value 1.
  Fact 2.25: Paraguay is listed under Americas with the value 1.
  Fact 2.26: China is listed under Asia with the value 200.
  Fact 2.27: Japan is listed under Asia with the value 99.
  Fact 2.28: South Korea is listed under Asia with the value 43.
  Fact 2.29: Saudi Arabia is listed under Asia with the value 39.
  Fact 2.30: Israel is listed under Asia with the value 24.
  Fact 2.31: India is listed under Asia with the value 20.
  Fact 2.32: Indonesia is listed under Asia with the value 17.
  Fact 2.33: Hong Kong is listed under Asia with the value 14.
  Fact 2.34: Thailand is listed under Asia with the value 11.
  Fact 2.35: United Arab Emirates is listed under Asia with the value 11.
  Fact 2.36: Malaysia is listed under Asia with the value 10.
  Fact 2.37: Singapore is listed under Asia with the value 9.
  Fact 2.38: Taiwan is listed under Asia with the value 9.
  Fact 2.39: Philippines is listed under Asia with the value 8.
  Fact 2.40: Lebanon is listed under Asia with the value 7.
  Fact 2.41: Kazakhstan is listed under Asia with the value 5.
  Fact 2.42: Kuwait is listed under Asia with the value 5.
  Fact 2.43: Qatar is listed under Asia with the value 5.
  Fact 2.44: Jordan is listed under Asia with the value 3.
  Fact 2.45: Bahrain is listed under Asia with the value 2.
  Fact 2.46: Macau is listed under Asia with the value 2.
  Fact 2.47: Oman is listed under Asia with the value 1.
  Fact 2.48: Vietnam is listed under Asia with the value 1.
  Fact 2.49: Spain is listed under Europe with the value 430.
  Fact 2.50: France is listed under Europe with the value 128.
  Fact 2.51: Italy is listed under Europe with the value 104.
  Fact 2.52: Russia is listed under Europe with the value 100.
  Fact 2.53: Portugal is listed under Europe with the value 87.
  Fact 2.54: Germany is listed under Europe with the value 77.
  Fact 2.55: United Kingdom is listed under Europe with the value 64.
  Fact 2.56: Poland is listed under Europe with the value 47.
  Fact 2.57: Greece is listed under Europe with the value 46.
  Fact 2.58: Turkey is listed under Europe with the value 41.
  Fact 2.59: Belgium is listed under Europe with the value 31.
  Fact 2.60: Netherlands is listed under Europe with the value 28.
  Fact 2.61: Romania is listed under Europe with the value 24.
  Fact 2.62: Switzerland is listed under Europe with the value 20.
  Fact 2.63: Austria is listed under Europe with the value 14.
  Fact 2.64: Sweden is listed under Europe with the value 12.
  Fact 2.65: Croatia is listed under Europe with the value 10.
  Fact 2.66: Ireland is listed under Europe with the value 9.
  Fact 2.67: Ukraine is listed under Europe with the value 9.
  Fact 2.68: Hungary is listed under Europe with the value 8.
  Fact 2.69: Bulgaria is listed under Europe with the value 6.
  Fact 2.70: Cyprus is listed under Europe with the value 6.
  Fact 2.71: Czech Republic is listed under Europe with the value 6.
  Fact 2.72: Finland is listed under Europe with the value 5.
  Fact 2.73: Lithuania is listed under Europe with the value 5.
  Fact 2.74: Norway is listed under Europe with the value 5.
  Fact 2.75: Serbia is listed under Europe with the value 5.
  Fact 2.76: Slovenia is listed under Europe with the value 5.
  Fact 2.77: Denmark is listed under Europe with the value 4.
  Fact 2.78: Latvia is listed under Europe with the value 4.
  Fact 2.79: Estonia is listed under Europe with the value 3.
  Fact 2.80: Azerbaijan is listed under Europe with the value 3.
  Fact 2.81: Bosnia and Herzegovina is listed under Europe with the value 3.
  Fact 2.82: Georgia is listed under Europe with the value 3.
  Fact 2.83: Luxembourg is listed under Europe with the value 3.
  Fact 2.84: Slovakia is listed under Europe with the value 3.
  Fact 2.85: Armenia is listed under Europe with the value 2.
  Fact 2.86: Albania is listed under Europe with the value 1.
  Fact 2.87: Andorra is listed under Europe with the value 1.
  Fact 2.88: Belarus is listed under Europe with the value 1.
  Fact 2.89: Iceland is listed under Europe with the value 1.
  Fact 2.90: Macedonia is listed under Europe with the value 1.
  Fact 2.91: Malta is listed under Europe with the value 1.
  Fact 2.92: Monaco is listed under Europe with the value 1.
  Fact 2.93: Montenegro is listed under Europe with the value 1.
  Fact 2.94: Australia is listed under Oceania with the value 19.
  Fact 2.95: New Zealand is listed under Oceania with the value 1.

Retrieved items:
<item 1>
Zara (retailer)
De Morgen ( in Dutch ) . 24 November 2012 . Jump up ^ `` Zara withdraws swastika handbags '' . BBC.co.uk . British Broadcasting Corporation . 19 September 2007
. Retrieved 25 April 2015 . Jump up ^ `` Spanish Fashion Store Zara Not ' Anti-Semetic ' '' . ADL.org . Anti-Defamation League . 30 September 2009 . Retrieved
25 April 2015 . Jump up ^ Guerra , Carolina ( 17 August 2011 ) . `` Marca Zara está envolvida em denúncia de trabalho escravo '' . VEJA ( in Portuguese ) .
Retrieved 22 June 2014 . Jump up ^ Antunes , Anderson ( 17 August 2011 ) . `` Zara Accused Of Alleged ' Slave Labor ' In Brazil '' . Forbes . ^ Jump up to :
Kaufman , Alexander ( 27 August 2014 ) . `` Zara Apologizes for Pajamas That Look Just Like A Concentration Camp Uniform '' . The Huffington Post .
</item 1>

<item 2>
Zara (retailer)
24 April 2005 . Retrieved 8 April 2016 . Jump up ^ `` Spains Zara Opens First Store in Korea '' . The Korea Times . 29 April 2008 . Retrieved 8 April 2016 .
Jump up ^ `` Fashion chain Zara opens its first Indian store '' . BBC . 31 May 2010 . Retrieved 8 April 2016 . Jump up ^ Emma Jordan ( 19 January 2011 ) . ``
Zara to Open in South Africa '' . iFashion . Retrieved 8 April 2016 . Jump up ^ `` Global phenomenon Zara finally opens in Sydney '' . Vogue. 19 April 2011 .
Retrieved 8 April 2016 . Jump up ^ `` Zara launches online boutique '' . fashionunited.com. 6 September 2010 . Retrieved 22 June 2014 . Jump up ^ `` Zara.com
launches in 5 more countries '' . Retrieved 30 May 2015 . Jump up ^ `` Inditex post record profits '' .
</item 2>

<item 3>
Zara (retailer)
Zara as of 2017 manages up to 20 clothing collections a year . Contents ( hide ) 1 History 1.1 Early history 1.2 Expansion 2 Products 3 Manufacturing and
distribution 3.1 Non-toxic clothing 4 Controversy 5 Stores 6 See also 7 References 8 External links History ( edit ) Early history ( edit ) Amancio Ortega
opened the first Zara store in 1975 in downtown A Coruña , Galicia , Spain . Ortega initially named the store Zorba after the classic film Zorba the Greek , but
after learning there was a bar with the same name two blocks away , they rearranged the letters molded for the sign to ' Zara . ' It is believed the extra ' a '
came from an additional set of letters that had been made for the company . The first store featured low - priced lookalike products of popular , higher - end
clothing fashions . Ortega opened additional stores throughout Spain .
</item 3>

<item 4>
Zara (retailer)
The company can design a new product and have finished goods in its stores in four to five weeks ; it can modify existing items in as little as two weeks .
Shortening the product life cycle means greater success in meeting consumer preferences . If a design does not sell well within a week , it is withdrawn from
shops , further orders are canceled and a new design is pursued . Zara monitors customers ' fashion changes . Zara has a range of basic designs that are carried
over from year to year , but some fashion forward designs can stay on the shelves less than four weeks , which encourages Zara fans to make repeat visits . An
average high - street store in Spain expects customers to visit three times a year . That goes up to 17 times for Zara . Non-toxic clothing ( edit ) In 2011 ,
Greenpeace started a dialog with Zara to ban harmful toxins from the clothing production . Greenpeace published its `` Toxic threads : the big fashion stitch -
up '' report in November 2012 as part of its Detox Campaign identifying companies that use harmful toxins in their manufacturing processes .
</item 4>

<item 5>
Zara (retailer)
Products ( edit ) Zara stores have men 's and women 's clothing , as well as children 's clothing ( Zara Kids ) . Zara 's products are supplied based on
consumer trends . Its highly responsive supply chain ships new products to stores twice a week . After products are designed , they take ten to fifteen days to
reach the stores . All of the clothing is processed through the distribution center in Spain . New items are inspected , sorted , tagged , and loaded into
trucks . In most cases , the clothing is delivered within 48 hours . Zara produces over 450 million items per year . Manufacturing and distribution ( edit )
Zara Almere - Heren The men 's department of a typical Zara store . Almere , Netherlands Zara clothing made in Portugal Zara store in New York City . Zara store
in Brisbane Zara store in Palma de Mallorca ( Spain ) . Zara store in Brussels ( Belgium ) . Reportedly , Zara needs just one week to develop a new product and
get it to stores , compared to the six - month industry average , and launches around 12,000 new designs each year .
</item 5>

<item 6>
Zara (retailer)
On September 2010 , Zara launched its online boutique . The website began in Spain , the UK , Portugal , Italy , Germany and France . In November that same year
, Zara Online extended the service to five more countries : Austria , Ireland , the Netherlands , Belgium and Luxembourg . Online stores began operating in the
United States in 2011 , Russia and Canada in 2013 , and Mexico , Romania , and South Korea in 2014 . . India In 4 october 2017 . Zara introduced the use of RFID
technology in its stores in 2014 . The RFID chips are located in the security tags which are removed from clothing when it is purchased and can be reused . The
chip allows the company to quickly take inventory by detecting radio signals from the RFID tags . When an item is sold , the stockroom is immediately notified
so that the item can be replaced . An item that is not on the shelf can easily be found with the RFID tag . In 2015 , Zara was ranked 30 on Interbrand 's list
of best global brands .
</item 6>

<item 7>
Zara (retailer)
Zara has a policy of zero advertising ; the company preferred to invest a percentage of revenues in opening new stores instead . Zara set up its own factory in
La Coruña ( a city known for its textile industry ) in 1980 , and upgraded to reverse milk - run - type production and distribution facilities in 1990 . This
approach , designed by Toyota Motor Corp. , was called the just - in - time ( JIT ) system . It enabled the company to establish a business model that allows
self - containment throughout the stages of materials , manufacture , product completion and distribution to stores worldwide within just a few days . Most of
the products Zara sells are manufactured in proximity countries like Spain , Portugal , Turkey and Morocco . While some competitors outsource all production to
Asia , Zara manufactures its most fashionable items -- half of all its merchandise -- at a dozen company - owned factories in Spain and Portugal and Turkey ,
particularly in Galicia and northern Portugal and Turkey . Clothes with a longer shelf life , such as basic T - shirts , are outsourced to low - cost suppliers
, mainly in Asia .
</item 7>

<item 8>
Zara (retailer)
Jump up ^ Robb Young ( 5 November 2013 ) . `` In North Africa , a Story of Morocco and the Rest '' . Business of Fashion . Retrieved 8 April 2016 . Jump up ^ ``
Zara opens in the Baltic republics by opening a store in Estonia '' . El Pais. 17 August 2004 . Retrieved 8 April 2016 . Jump up ^ `` Milestones in Hungary 's
fashion life '' . Property Magazine . 11 October 2012 . Retrieved 8 April 2016 . Jump up ^ `` Zara launches online shop in Romania '' . Romania Insider. 1 April
2014 . Retrieved 8 April 2016 . Jump up ^ `` Zara Opens in Costa Rica '' . Inside Costa Rica . 16 May 2005 . Retrieved 8 April 2016 . Jump up ^ `` Mitra
Adiperkasa offers everything , from Zara to Starbucks '' . The Jakarta Post . 24 April 2005 . Retrieved 8 April 2016 .
</item 8>

<item 9>
Zara (retailer)
When the news was eventually picked up by media outlets , and Inditex , Zara 's owning company , was asked to comment on the issue , Inditex replied that the
items in question have been suspended from sale , and that they are in contact with Bassen 's lawyer to clarify and address the issue . In November 2017 ,
customers shopping at Zara stores in Istanbul , Turkey found handwritten notes purportedly from Turkish workers in the pockets of in - store garments asking
shoppers to pressure Zara into paying them the wages they claim they are owed . Stores ( edit ) There are over 2,100 Zara stores located across 88 countries .
Zara usually selects the best located and most expensive real estate locations in the world to open its flagship stores . Zara 's flagship stores : Fifth Avenue
, New York Oxford Street , London Calle Serrano , Madrid Via del Corso , Rome Champs - Élysées , Paris Oscar Freire Street , Sao Paulo Corso Vittorio Emanuele ,
Milan Nevsky Prospect , Saint Petersburg Shibuya and Ginza , Tokyo Myeongdong in Seoul Flora Fountain in Mumbai The number of Zara stores in each country ,
</item 9>

<item 10>
Zara (retailer)
inditex.com . Jump up ^ https://www.forbes.com/companies/zara/ Jump up ^ http://www.businessinsider.de/fast-fashion-is-getting-faster-2017-5?r=US&IR=T Jump up ^
`` Global stretch '' . The Economist. 10 March 2011 . Retrieved 5 November 2015 . Jump up ^ `` Looking good can be extremely bad for the planet '' . The
Economist . Retrieved 2017 - 04 - 16 . ^ Jump up to : Hansen , Suzy ( 9 November 2012 ) . `` How Zara Grew Into the World 's Largest Fashion Retailer '' . The
New York Times . p. 2 . Jump up ^ How Zara became the world 's biggest fashion retailer . Graham Ruddick. 20 October 2014 . Telegraph . accessed 5 April 2016
Jump up ^ Spanish domination -- Zara brand profile Jump up ^ `` Why high street giant Zara always gets it right '' . Irish Independent . 29 October 2015 .
</item 10>

<item 11>
Zara (retailer)
no URL CS1 Dutch - language sources ( nl ) CS1 Portuguese - language sources ( pt ) CS1 Spanish - language sources ( es ) Use dmy dates from December 2014
Official website different in Wikidata and Wikipedia Talk Contents About Wikipedia Asturianu Azərbaycanca Беларуская Беларуская ( тарашкевіца ) ‎ Български
Català Cebuano Čeština Dansk Deutsch Ελληνικά Español Esperanto Euskara فارسی Français Galego 한국어 Հայերեն Bahasa Indonesia Italiano עברית ქართული Қазақша
Latviešu Lietuvių Magyar Malagasy مصرى Bahasa Melayu Nederlands 日本 語 Norsk Polski Português Română Русский Scots Српски / srpski Suomi Svenska Türkçe
</item 11>

<item 12>
Zara (retailer)
The Huffington Post . Retrieved 25 April 2015 . Jump up ^ Grinberg , Emanuella ( 28 August 2014 ) . `` Retailer pulls shirts reminiscent of Holocaust '' .
CNN.com . Cable News Network . Retrieved 25 April 2015 . Jump up ^ http://jezebel.com/zara-copies-indie-artists-work-then-says-shes-not-famo-1783970547 Jump up
^ Addady , Michal ( 20 July 2016 ) . `` 12 Artists Are Accusing Zara of Stealing Their Designs '' . Fortune . Retrieved 4 October 2017 . Jump up ^ Young , Sarah
( November 5 , 2017 ) . `` Unpaid laborers are ' slipping pleas for help into Zara clothes '' . The Independent . Retrieved November 5 , 2017 . Jump up ^ How
Zara became the world 's biggest fashion retailer . 20 October 2014 . Graham Ruddick .
</item 12>

<item 13>
Zara (retailer)
Ortega opened additional stores throughout Spain . During the 1980s , Ortega changed the design , manufacturing , and distribution process to reduce lead times
and react to new trends in a quicker way , which he called `` instant fashions '' . The improvements included the use of information technologies and using
groups of designers instead of individuals . Zara 's previous logo Expansion ( edit ) In 1988 , the company started its international expansion through Porto ,
Portugal . In 1989 , it entered the United States , and then France in 1990 . During the 1990s , Zara expanded to Mexico ( 1992 ) , Greece , Belgium and Sweden
( 1993 ) . In the early 2000s , Zara opened its first stores in Japan and Singapore ( 2002 ) , Russia and Malaysia ( 2003 ) , China , Morocco , Estonia ,
Hungary and Romania ( 2004 ) , the Philippines , Costa Rica and Indonesia ( 2005 ) , South Korea ( 2008 ) , India ( 2010 ) , and South Africa and Australia (
2011 ) .
</item 13>

<item 14>
Zara (retailer)
Jump up ^ `` Zara launches online in South Korea '' . Inside Retail. 7 October 2014 . Retrieved 29 April 2016 . Jump up ^ `` Inditex : Zara to launch online
platforms in South Korea and Mexico '' . Evigo. 12 December 2013 . Retrieved 29 April 2016 . Jump up ^ Bjork , Christopher ( 16 September 2014 ) . `` Zara
Builds Its Business Around RFID '' . The Wall Street Journal . Retrieved 29 April 2016 . Jump up ^ `` Zara '' . Interbrand . Retrieved 9 June 2016 . Jump up ^
The Future of Fashion Retailing : The Zara Approach 25 October 2012 . Greg Petro . Forbes . accessed 5 April 2016 Jump up ^ Zara 's Fast - Fashion Edge . Susan
Berfield and Manuel Baigorri. 14 November 2013 . Bloomberg . accessed 5 April 2016 Jump up ^ Burgen , Stephen .
</item 14>

<item 15>
Zara (retailer)
Jump up ^ `` Inditex post record profits '' . Retrieved 30 May 2015 . Jump up ^ `` Zara 's Secret To Success : The New Science Of Retailing '' . Forbes . 14
October 2013 . Retrieved 29 April 2016 . Jump up ^ Mary Kim ( 12 February 2013 ) . `` Zara To Launch Canadian Online Story '' . The Huffington Post . Retrieved
29 April 2016 . Jump up ^ Michelle Reddick ( 5 March 2013 ) . `` Zara launches online shopping in Canada '' . Toronto Life . Retrieved 29 April 2016 . Jump up ^
Katie Evans ( 10 September 2014 ) . `` Zara sells online in Mexico '' . Internet Retailer . Retrieved 29 April 2016 . Jump up ^ `` Zara launches online store in
Romania '' . Ecommerce News . 28 March 2014 . Retrieved 29 April 2016 . Jump up ^ `` Zara launches online in South Korea '' . Inside Retail.
</item 15>

<item 16>
Zara (retailer)
: 128 Italy : 104 Russia : 100 Portugal : 87 Germany : 77 United Kingdom : 64 Poland : 47 Greece : 46 Turkey : 41 Belgium : 31 Netherlands : 28 Romania : 24
Switzerland : 20 Austria : 14 Sweden : 12 Croatia : 10 Ireland : 9 Ukraine : 9 Hungary : 8 Bulgaria : 6 Cyprus : 6 Czech Republic : 6 Finland : 5 Lithuania : 5
Norway : 5 Serbia : 5 Slovenia : 5 Denmark : 4 Latvia : 4 Estonia : 3 Azerbaijan : 3 Bosnia and Herzegovina : 3 Georgia : 3 Luxembourg : 3 Slovakia : 3 Armenia
: 2 Albania : 1 Andorra : 1 Belarus : 1 Iceland : 1 Macedonia : 1 Malta : 1 Monaco : 1 Montenegro : 1 Oceania Australia : 19 New Zealand : 1 See also ( edit )
Spain portal Companies portal Fashion portal Bonds ( clothing ) Gap Inc . H&M List of companies of Spain European Retail Round Table References ( edit ) Jump up
^ `` Zara '' . inditex.com .
</item 16>

<item 17>
Zara (retailer)
Zara ( retailer ) - Wikipedia Zara ( retailer ) Jump to : navigation , search Zara España , S.A. Type Sociedad Anónima Industry Retail Founded Arteixo , Galicia
( 24 May 1974 ; 43 years ago ( 1974 - 05 - 24 ) ) Founder Amancio Ortega Headquarters Arteixo , Galicia Number of locations 2266 stores Area served Worldwide
Products Clothing Revenue US $ 15.9 billion ( 2016 ) Parent Inditex Website zara.com Zara ( Spanish : ( ˈθaɾa ) ) is a Galician fast fashion ( clothing and
accessories ) retailer based in Arteixo , Galicia . The company was founded in 1975 by Amancio Ortega and Rosalía Mera . It is the main brand of the Inditex
group , the world 's largest apparel retailer . The fashion group also owns brands such as Massimo Dutti , Pull&Bear , Bershka , Stradivarius , Oysho , Zara
Home , and Uterqüe .
</item 17>

<item 18>
Zara (retailer)
20 October 2014 . Graham Ruddick . accessed 5 April 2016 Jump up ^ Zara new season styles : what to buy at the Spanish giant right now . Linda Sharkey. 29 May
2015 . Independent . accessed 5 April 2016 Jump up ^ `` Presencia internacional '' . inditex.com. 30 April 2015 . Retrieved 9 September 2015 . Jump up ^ ``
Localizador de tiendas '' ( in Spanish ) . Zara.com . Retrieved 11 June 2015 . External links ( edit ) Official website Media related to Zara ( clothing ) at
Wikimedia Commons Retrieved from `` https://en.wikipedia.org/w/index.php?title=Zara_(retailer)&oldid=819154896 '' Categories : Clothing brands of Spain Clothing
retailers of Spain Companies based in Galicia Clothing companies established in 1974 Retail companies established in 1974 1974 establishments in Spain Inditex
brands Hidden categories : Pages using citations with accessdate and no URL CS1 Dutch - language sources ( nl ) CS1 Portuguese - language sources ( pt )
</item 18>

<item 19>
Zara (retailer)
Irish Independent . 29 October 2015 . Jump up ^ `` Fashion invasion '' . The Economist. 8 December 2012 . Retrieved 8 April 2016 . Jump up ^ Kreknina ,
Aleksandra ( 25 October 2012 ) . `` Zara plans to open over 50 shops in Russia every year '' . Russia Beyond The Headlines . Retrieved 8 April 2016 . ^ Jump up
to : John Dawson ; Roy Larke ; Masao Mukoyama ( 21 August 2006 ) . Strategic Issues in International Retailing . Routledge . access - date = requires url = (
help ) Jump up ^ Robert D. Hisrich ; Claudine Kearney ( 25 June 2013 ) . Managing Innovation and Entrepreneurship . Sage Publications . Jump up ^ `` Zara takes
a cautious step into China '' . Just - Style . 6 September 2004 . Retrieved 8 April 2016 . Jump up ^ Robb Young ( 5 November 2013 ) .
</item 19>

<item 20>
Zara (retailer)
as of 31 November 2017 : Africa South Africa : 9 Egypt : 5 Morocco : 4 Tunisia : 3 Algeria : 1 Americas United States : 85 Mexico : 84 Brazil : 56 Canada : 32
Colombia : 14 Argentina : 10 Chile : 9 Venezuela : 8 Peru : 4 Puerto Rico : 4 Dominican Republic : 3 Guatemala : 3 Panama : 3 Costa Rica : 2 Ecuador : 2 El
Salvador : 2 Honduras : 2 Uruguay : 2 Aruba : 1 Nicaragua : 1 Paraguay : 1 Asia China : 200 Japan : 99 South Korea : 43 Saudi Arabia : 39 Israel : 24 India : 20
Indonesia : 17 Hong Kong : 14 Thailand : 11 United Arab Emirates : 11 Malaysia : 10 Singapore : 9 Taiwan : 9 Philippines : 8 Lebanon : 7 Kazakhstan : 5 Kuwait :
5 Qatar : 5 Jordan : 3 Bahrain : 2 Macau : 2 Oman : 1 Vietnam : 1 Europe Spain : 430 France : 128 Italy : 104 Russia : 100 Portugal : 87 Germany : 77 United
</item 20>
=== END ITEM id=1a54b9673ac14279 ===

=== ITEM id=ca90a60ad0526e41 ===
Gold sentences and facts:
Sentence 0: Jerome John Garcia (August 1, 1942 – August 9, 1995) was an American singer-songwriter and guitarist, best known for his work as the lead guitarist and as a vocalist with the band the Grateful Dead, which came to prominence during the counterculture era in the 1960s.
  Fact 0.0: Jerome John Garcia was born August 1, 1942.
  Fact 0.1: Jerome John Garcia died August 9, 1995.
  Fact 0.2: Jerome John Garcia was an American singer-songwriter.
  Fact 0.3: Jerome John Garcia was an American guitarist.
  Fact 0.4: Jerome John Garcia was best known for his work as the lead guitarist of the Grateful Dead.
  Fact 0.5: Jerome John Garcia was best known for his work as a vocalist with the Grateful Dead.
  Fact 0.6: The Grateful Dead came to prominence during the counterculture era in the 1960s.
Sentence 1: Joe Gooch (born 3 May 1977) was Ten Years After's most recent lead vocalist and lead guitarist.
  Fact 1.0: Joe Gooch was born 3 May 1977.
  Fact 1.1: Joe Gooch was Ten Years After's most recent lead vocalist.
  Fact 1.2: Joe Gooch was Ten Years After's most recent lead guitarist.

Retrieved items:
<item 1>
On Broadway: Act One – October 28th, 1987
On Broadway: Act One – October 28th, 1987 is a three-CD live album by the Jerry Garcia Band and the Jerry Garcia Acoustic Band, two music groups led by Grateful
Dead guitarist and singer Jerry Garcia.

 It contains three complete sets of music, recorded at the Lunt-Fontanne Theatre in New York City on October 28, 1987.

 It was released by ATO Records on June 23, 2015.
</item 1>

<item 2>
Roger Garis
Roger (Carroll) Garis, ((1901--) 10, 1901 – (1967--) 30, 1967 ) was an American author known as a writer for magazines and the author of "The Outboard Boys"
series of books.

 Roger also wrote several books under pseudonyms for the Stratemeyer Syndicate, as his parents did (see My Father Was Uncle Wiggily for further details).
</item 2>

<item 3>
Garcia Plays Dylan
Garcia Plays Dylan is an album composed of various live performances featuring Jerry Garcia playing covers of Bob Dylan songs.

 It is culled from performances from 1973–1995, and features Garcia playing with Grateful Dead, Legion of Mary, Jerry Garcia Band, and Garcia-Saunders.

 Garcia takes lead vocals on all tracks.
</item 3>

<item 4>
The Promised Land (Sagol 59 album)
The Promised Land: The Grateful Dead / Jerry Garcia Hebrew Project is a 2015 album by Sagol 59 and Ami Yares, featuring Hebrew language covers of songs by The
Grateful Dead and Jerry Garcia.

 It was released on April 17, 2015.

 The album was followed, in August 2015, by "The Promised Land Acoustic Sessions" EP, which contained four additional recordings: Hebrew renditions of "Ripple",
"Brown Eyed Women", "Friend of The Devil" and "Ship Of Fools".

 "The Pita Tapes" followed in March 2016, containing two unreleased demo recordings of songs often covered by The Grateful Dead and Garcia (Merle Haggard's
"Mama Tried" and Johnny Russell's "Catfish John").

 A nine-track limited edition Vinyl LP was released on April 2016.

 On August 1, 2016, studio recordings of "Deep Elem Blues" and "Half-Step Mississippi Uptown Toodeloo" were released digitally, to coincide with Garcia's
birthday.
</item 4>

<item 5>
Jerry Garcia
Jerome John Garcia (August 1, 1942 – August 9, 1995) was an American singer-songwriter and guitarist, best known for his work as the lead guitarist and as a
vocalist with the band the Grateful Dead, which came to prominence during the counterculture era in the 1960s.

 Although he disavowed the role, Garcia was viewed by many as the leader or "spokesman" of the group.
</item 5>

<item 6>
Joe Gooch
Joe Gooch (born 3 May 1977) was Ten Years After's most recent lead vocalist and lead guitarist.
</item 6>

<item 7>
Go Too
Go Too (1977) is Go's third album.

 Go was founded by Stomu Yamashta, Steve Winwood and Michael Shrieve.

 For this album, Jess Roden replaced Steve Winwood (who had left the group).

 The style of the music became modified accordingly.

 In addition, Linda Lewis was hired as a singer.

 Together with Paul Jackson, Jr. and the orchestra of Martyn Ford the album unified various soundscapes.
</item 7>

<item 8>
Howard R. Garis
Howard Roger Garis ((1873--) 25, 1873 – (1962--) 6, 1962 ) was an American author, best known for a series of books, published under his own name, that featured
the character of Uncle Wiggily Longears, an engaging elderly rabbit.

 Garis and his wife were possibly the most prolific children's authors of the early 20th century.

 Many of his books were illustrated by Lansing Campbell.
</item 8>

<item 9>
The Very Best of Jerry Garcia
The Very Best of Jerry Garcia is a compilation album with recordings by Jerry Garcia, Grateful Dead, Jerry Garcia Band, Old and in the Way, Jerry Garcia
Acoustic Band, and Reconstruction.

 It is meant to showcase Jerry's non-Grateful Dead work.
</item 9>

<item 10>
Gary Johnson
Gary Earl Johnson (born January 1, 1953) is an American businessman, author, and politician.

 He was the 29th Governor of New Mexico from 1995 to 2003 as a member of the Republican Party.

 He was also the Libertarian Party nominee for President of the United States in the 2012 and 2016 elections.
</item 10>

<item 11>
Sugaree
"Sugaree" is a song written by long-time Grateful Dead lyricist Robert Hunter and composed by guitarist Jerry Garcia.

 It was written for Jerry Garcia's first solo album "Garcia", which was released in January 1972.

 As with the songs on the rest of the album, Garcia plays every instrument himself (except drums, played by Bill Kreutzmann), including acoustic guitar, bass
guitar, and an electric guitar played through a Leslie speaker.
</item 11>

<item 12>
John Garabedian
John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).

 He is best known as the creator and former long-time host of "Open House Party".

 He has been involved in Massachusetts radio and television stations for over fifty years.

 Garabedian currently owns three homes, all in New England: one in Southborough, Massachusetts, another on Cape Cod, and a cabin-like home in Cabot, Vermont.
</item 12>

<item 13>
Cecil Gant
Cecil Gant (April 4, 1913 – February 4, 1951) was an American blues singer, songwriter and pianist, whose recordings of both ballads and "fiery piano rockers"
were successful in the mid- and late 1940s, and influenced the early development of rock and roll.

 His biggest hit was the 1944 ballad, "I Wonder".
</item 13>

<item 14>
Goffman (disambiguation)
Erving Goffman (1922–1982) was a Canadian sociologist
</item 14>

<item 15>
Howard Jones’s 1996 *Live Acoustic America* captures a sold-out Los Angeles show from a worldwide tour, featuring pared-back hits, album tracks, “Come
Together,” and percussionist Carol Steele. Jerry Garcia (1942–1995), Grateful Dead guitarist and vocalist, composed “Sugaree” with Robert Hunter for his 1972
solo album. *Garcia Plays Dylan* compiles 1973–95 live Dylan covers. Bluegrass musician Sandy Rothman
</item 15>

<item 16>
Cats Under the Stars
Cats Under the Stars is an album by the Jerry Garcia Band.

 Released in 1978, it is the only studio album credited to the band.

 It was Jerry Garcia's first album on the Arista label and his first LP using the band name Jerry Garcia Band.

 It includes only one song that was performed by the Grateful Dead.

 Keith and Donna Godchaux, who were at the time members of the Garcia Band, contributed to the music.
</item 16>

<item 17>
Sunshine Becker
Sunshine Becker (born Sunshine Flower Garcia on July 1, 1972) is an American singer who performed backing vocals for the band Furthur.

 Despite her maiden name, Garcia, she is not related to Jerry Garcia, an incorrect assumption made by some because of her involvement with Furthur, a
post-Garcia incarnation of the Grateful Dead.

 Similarly, despite her first name, Sunshine, she is not to be confused with Sunshine Kesey, daughter of Ken Kesey and Carolyn Adams (aka Mountain Girl or MG),
Jerry Garcia's second wife.
</item 17>

<item 18>
The J. Geils Band
The J. Geils Band was an American rock band formed in 1968, in Worcester, Massachusetts, under the leadership of guitarist John "J." Geils.

 The other band members included vocalist Peter Wolf, harmonica player Richard "Magic Dick" Salwitz, drummer Stephen Bladd, vocalist/keyboardist Seth Justman
and bassist Danny Klein.

 Wolf and Justman served as principal songwriters.

 The band played R&B-influenced blues rock during the 1970s and soon achieved commercial success before moving towards a more mainstream radio-friendly sound in
the early 1980s, which brought the band to its commercial peak.

 After Wolf left the band in 1983 to pursue a solo career, the band released one more album in 1984 with Justman on lead vocals before breaking up in 1985.

 Beginning in 1999, the band had several reunions prior to the death of its namesake founder J. Geils on April 11, 2017.
</item 18>

<item 19>
Sandy Rothman
Sandy Rothman (born January 30, 1946, Miami, Florida) is a San Francisco Bay Area bluegrass multi-instrumentalist and record producer.

 He plays mandolin, dobro and banjo, and he also sings.

 Rothman was a friend and colleague of Grateful Dead bandleader Jerry Garcia, and a member of the Jerry Garcia Acoustic Band.

 He played bluegrass with Garcia and David Nelson as the Black Mountain Boys in 1964, and has played with Bill Monroe and his Blue Grass Boys, Earl Taylor, Red
Allen, Jimmie Skinner, Larry Sparks, the Kentucky Colonels, Country Joe McDonald, Kathy Kallick and Clarence White, among other musicians.

 He has been described as "one of the chief biscuits when and where bluegrass music is discussed, scribed, or performed in northern California."
</item 19>

<item 20>
George Thorogood
George Thorogood (born February 24, 1950) is an American musician, singer and songwriter from Wilmington, Delaware.

 His "high-energy boogie-blues" sound became a staple of 1980s rock radio, with hits like his original songs "Bad to the Bone" and "I Drink Alone".

 He has also helped popularize older songs by American icons, such as "Move It on Over", "Who Do You Love?

", and "House Rent Boogie/One Bourbon, One Scotch, One Beer", which became staples of classic rock radio.
</item 20>
=== END ITEM id=ca90a60ad0526e41 ===
