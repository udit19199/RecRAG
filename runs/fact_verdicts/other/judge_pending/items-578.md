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

=== ITEM id=1f73ee1d062ab445 ===
Gold sentences and facts:
Sentence 0: On February 25, 2017 he lost to Jarrett Hurd for the International Boxing Federation light middleweight world title.
  Fact 0.0: On February 25, 2017, this person lost to Jarrett Hurd.
  Fact 0.1: The February 25, 2017 loss was for the International Boxing Federation light middleweight world title.
Sentence 1: Jarrett Hurd (born August 31, 1990) is an American light middleweight boxer from Accokeek, Maryland.
  Fact 1.0: Jarrett Hurd was born on August 31, 1990.
  Fact 1.1: Jarrett Hurd is an American light middleweight boxer.
  Fact 1.2: Jarrett Hurd is from Accokeek, Maryland.

Retrieved items:
<item 1>
Tony Harrison (boxer)
On February 25, 2017 he lost to Jarrett Hurd for the International Boxing Federation light middleweight world title.

 The fight was originally supposed to be a title eliminator for the right to fight Jermall Charlo, but when Charlo vacated the title, the fight was elevated to
be for the vacant title.

 Harrison boxed well for majority of the first half of the fight but began to fade thereafter the finish came in round 9 when Hurd landed a right hand that
floored Harrison,
</item 1>

<item 2>
Rashad Evans
Rashad Anton Evans (born September 25, 1979) is an American mixed martial artist currently competing in the Middleweight division of the Ultimate Fighting
Championship.

 A professional competitor since 2003, Evans was the Heavyweight winner of The Ultimate Fighter 2 and is also a former UFC Light Heavyweight Champion.
</item 2>

<item 3>
Scott Dixon (boxer)
"Super" Scott Dixon ( (1976--) 28 1976 (age (2017)-(1976)-((11)<(09)or(11)==(09)and(30)<(28)) ) ) born in Hamilton is a Scottish professional feather/super
feather/light/light welter/welter/light middle/middle/super middleweight boxer of the 1990s, 2000s and 2010s, who won the British Boxing Board of Control
(BBBofC) Scottish Area welterweight title, World Boxing Board (WBB) welterweight title, World Boxing Union (German Version) super middleweight title, and
Commonwealth welterweight title, and was a challenger for the World Athletic Association (WAA) welterweight title against Michael Carruth, BBBofC British
welterweight title against Derek Roche, World Boxing Federation (WBF) light middleweight title against Steve Roberts, World Boxing Organization (WBO)
Inter-Continental light middleweight title against Anthony Farnell, and World Boxing Union (WBU) light middleweight title against Mehrdad Takalobigashi, his
professional fighting weight varied from 125 lb , i.e.
</item 3>

<item 4>
Nedal Hussein
Oriental and Pacific Boxing Federation (OPBF) featherweight title against Hiroyuki Enoki, and Oriental and Pacific Boxing Federation (OPBF) super featherweight
title against Takashi Uchiyama, his professional fighting weight varied from 117+1/4 lb , i.e. bantamweight to 132+3/4 lb , i.e. lightweight.
</item 4>

<item 5>
Guy Waters
Guy "Arc Angel" Waters ( (1964--) 25 1964 (age (2017)-(1964)-((11)<(01)or(11)==(01)and(30)<(25)) ) ) is an Australian professional welter/light
middle/middle/super middle/light heavy/cruiserweight boxer of the 1980s, 1990s and 2000s who won the New South Wales State (Australia) light heavyweight title,
Australian light heavyweight title, Oriental and Pacific Boxing Federation (OPBF) light heavyweight title, Australasian Light Heavyweight Title, World Boxing
Federation (WBF) light heavyweight title, International Boxing Federation (IBF) Pan Pacific super middleweight title, Oriental and Pacific Boxing Federation
(OPBF) super middleweight title, and Commonwealth light heavyweight title, and was a challenger for the WBC light heavyweight title against Dennis Andries,
World Boxing Association (WBA) World light heavyweight title against Virgil Hill, World Boxing Council (WBC) cruiserweight title against Juan Carlos Gómez, and
Commonwealth super middleweight title against David Starie, his professional fighting weight varied from 167+1/2 lb , i.e.
</item 5>

<item 6>
Richard Williams (boxer)
Richard "The Secret" Williams ( (1971--) 09 1971 (age (2017)-(1971)-((11)<(05)or(11)==(05)and(30)<(09)) ) is an English professional light middle/middle/super
middleweight boxer of the 1990s, 2000s and 2010s who won the International Boxing Organization (IBO) light middleweight title, and Commonwealth light
middleweight title (twice), and was a challenger for the International Boxing Organization (IBO) light middleweight title against Sergio Gabriel Martinez, and
British Boxing Board of Control (BBBofC) British middleweight title against Howard Eastman, his professional fighting weight varied from 149+3/4 lb , i.e. light
middleweight to 162+1/4 lb , i.e. super middleweight.

 Richard Williams is trained by Brian Lawrence, and managed by Barry Hearn, and John Rooney.
</item 6>

<item 7>
Guy Waters
super middleweight to 185+1/4 lb , i.e. cruiserweight.
</item 7>

<item 8>
Jarrett Hurd
Jarrett Hurd (born August 31, 1990) is an American light middleweight boxer from Accokeek, Maryland.
</item 8>

<item 9>
Kevin Kelly (boxer)
Kevin "Bones" Kelly (born August 7, 1969 in La Perouse, New South Wales) is an Australian retired professional welter/light middle/middleweight boxer of the
1990s and 2000s who won the South Australia State welterweight title, New South Wales (Australia) State welterweight title, New South Wales (Australia) State
light middleweight title, Australian light middleweight title, Pan Asian Boxing Association (PABA) light middleweight title, World Boxing Union (WBU)
middleweight title, and Commonwealth light middleweight title (twice), and was a challenger for the World Boxing Association (WBA) World light middleweight
title against David Reid, and World Boxing Organization (WBO) Inter-Continental light middleweight title against Gary Lockett, his professional fighting weight
varied from 142 lb , i.e. welterweight to 158+1/4 lb , i.e. middleweight.
</item 9>

<item 10>
Scott Dixon (boxer)
featherweight to 167+1/2 lb , i.e. Super middleweight.
</item 10>

<item 11>
Jack Marshman
Jack "Hammer" Marshman (born December 19, 1989) is a Welsh mixed martial artist.

 He was the Middleweight Cage Warriors Fighting Championship (CWFC) champion and Lonsdale Middleweight Champion.

 He currently competes in Middleweight division in the Ultimate Fighting Championship(UFC).
</item 11>

<item 12>
Steve Foster (boxer)
Steve "The Viking" Foster ( (1960--) 28 1960 (age 56 ) ) born in Salford is a retired English professional boxer of the 1980s and '90s who won the Commonwealth
light middleweight title and IBF Inter-Continental light middleweight title, and was a challenger for the World Boxing Association (WBA) Inter-Continental light
middleweight title against Shaun Cummins, BBBofC British light middleweight title against Robert McCracken, International Boxing Federation (IBF)
Inter-Continental light middleweight title against Bahre Ahmeti, World Boxing Organization (WBO) light middleweight title against Ronald "Winky" Wright, BBBofC
British middleweight title against Howard Eastman, World Boxing Federation (WBF) middleweight title against Cornelius Carr, and International Boxing
Organization (IBO) middleweight title against Mpush Makambi, his professional fighting weight varied from 146 lb , i.e. welterweight to 167 lb , i.e. super
middleweight.
</item 12>

<item 13>
Vitor Belfort
Vitor Vieira Belfort (] ; born April 1, 1977) is a Brazilian mixed martial artist currently competing in the Middleweight division of the Ultimate Fighting
Championship.

 He is the former UFC Light Heavyweight Champion, UFC 12 Heavyweight Tournament Champion, and the Cage Rage World Light Heavyweight Champion.

 As of June 16, 2017, he is the #11 contender in official UFC Middleweight rankings.
</item 13>

<item 14>
Nedal Hussein
Nedal "Skinny" Hussein (born 1 December 1977) is an Australian professional bantam/super bantam/feather/super feather/Lightweight boxer of the 1990s and 2000s
who won the Australian super bantamweight title, Australian bantamweight title, International Boxing Federation (IBF) Pan Pacific featherweight title, World
Boxing Federation (WBF) featherweight title, World Boxing Union (WBU) super bantamweight title, World Boxing Organization (WBO) Asia Pacific super featherweight
title, International Boxing Federation (IBF) Pan Pacific super featherweight title, International Boxing Organization (IBO) Inter-Continental super
featherweight title, and Commonwealth super bantamweight title, and was a challenger for the World Boxing Council (WBC) International super bantamweight title
against Manny Pacquiao, World Boxing Council (WBC) super bantamweight title against Óscar Larios, World Boxing Organization (WBO) featherweight title against
Scott Harrison, Oriental and Pacific Boxing Federation (OPBF) featherweight title against Hiroyuki Enoki,
</item 14>

<item 15>
David Branch (fighter)
David Branch (born September 26, 1981) is an American mixed martial artist currently competing in the Middleweight division of the Ultimate Fighting
Championship.

 A professional competitor since 2007, he has also formerly competed for the World Series of Fighting, Bellator, Shark Fights, and Titan FC.

 Branch was the inaugural World Series of Fighting Light Heavyweight and Middleweight Champion.

 He is currently ranked as the #9 Middleweight in the world according to Sherdog.
</item 15>

<item 16>
Tony Bonello
Tony Bonello is an Australian professional mixed martial artist and grappler who is currently signed to ONE FC.

 A professional competitor since 2000, he has formerly competed for EliteXC, King of the Cage and Pancrase.

 Bonello is the former, King of the Cage Middleweight Superfight Champion, the former King of the Cage Light Heavyweight Champion, and the former King of the
Cage Cruiserweight Champion.

 14 of his 16 career wins have come by way of submission.
</item 16>

<item 17>
Andre Thysse
super middleweight to 175 lb , i.e. light heavyweight.
</item 17>

<item 18>
Luke Barnatt
Luke Barnatt (born 13 April 1988) is an English mixed martial artist who fought as a Middleweight for the Ultimate Fighting Championship.

 He was a member of FX's , and has also competed for BAMMA and UCMMA in England.

 At 6' 6" Barnatt is one of the tallest fighters currently competing in his weight class.

 Barnatt received his nickname "Bigslow" from brothers John Maguire and Tommy Maguire, for his size and being slow in response to their jokes and insults.

 Barnatt competes in the middleweight division of the Absolute Championship Berkut.
</item 18>

<item 19>
Luke Zachrich
Luke Zachrich (born October 1, 1981) is an American mixed martial artist and former professional boxer who formerly competed in the Middleweight division of the
Ultimate Fighting Championship A professional mixed martial arts competitor since 2006, Zachrich was a member of Team Forrest on the seventh season of The
Ultimate Fighter, and has also fought for King of the Cage, Xtreme Fighting Organization, Bellator, and Ultimate Victory Challenge, the latter of which he was
the inaugural Middleweight Champion.
</item 19>

<item 20>
Andre Thysse
Andre Thysse ( (1968--) 07 1968 (age (2017)-(1968)-((11)<(02)or(11)==(02)and(30)<(07)) ) ) born in Germiston, is a South African professional super middle/light
heavyweight boxer of the 1990s and 2000s who won the Gauteng super middleweight Title, South African super middleweight title, and Commonwealth super
middleweight title, and was a challenger for the International Boxing Organization (IBO) super middleweight title against Brian Magee, World Boxing Council
(WBC) super middleweight title against Markus Beyer, World Boxing Council (WBC) International super middleweight title against Mikkel Kessler, WBC International
super middleweight title against Jürgen Brähmer, World Boxing Council (WBC) Continental Americas super middleweight title against Lucian Bute, World Boxing
Council (WBC) International light heavyweight title against Adrian Diaconu, and International Boxing Federation (IBF) Australasian super middleweight title
against Sakio Bika, his professional fighting weight varied from 163+3/4 lb , i.e.
</item 20>
=== END ITEM id=1f73ee1d062ab445 ===

=== ITEM id=5f2c8585a5009359 ===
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
Championship ( Vikings ) 27 -- 10 Tom Landry NFL NFC East 3rd 8 6 0 Tom Landry NFL NFC East 2nd 10 0 Won Divisional Playoffs ( Vikings ) 17 -- 14 Won Conference
Championship ( Rams ) 37 -- 7 Lost Super Bowl X ( Steelers ) 21 -- 17 Tom Landry 1976 1976 NFL NFC East 1st 11 0 Lost Divisional Playoffs ( Rams ) 14 -- 12 Tom
Landry 1977 1977 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Bears ) 37 -- 7 Won Conference Championship ( Vikings ) 23 -- 6 Won Super Bowl XII ( 2 ) (
Broncos ) 27 -- 10 Tony Dorsett ( OROY ) Harvey Martin ( DPOY , SB MVP ) Randy White ( SB MVP ) Tom Landry 1978 1978 NFL NFC East 1st 12 0 Won Divisional
Playoffs ( Falcons ) 27 -- 20 Won Conference Championship ( Rams ) 28 -- 0 Lost Super Bowl XIII ( Steelers ) 35 -- 31 Tom Landry 1979
</item 1>

<item 2>
List of Dallas Cowboys seasons
Also , they did not have a single winning record in this period . Between 1986 and 1990 the Cowboys had losing records in each season as veteran coach Landry
retired and the team was radically overhauled , with the low point being the NFL 's second 15 - loss season ( after the 1980 Saints ) in 1989 . After losing a
Divisional playoff Game in 1996 , the Cowboys between 1997 and 2008 lost five consecutive playoff games , one after a franchise - record 13 -- 3 season in 2007
, during which most predicted the Cowboys would break this streak . This streak finally came to an end when the Cowboys finally beat their bitter rival , the
Philadelphia Eagles 34 -- 14 after an 11 -- 5 season in 2009 . Seasons ( edit ) NFL Champions ( 1920 -- 1969 ) Super Bowl Champions ( 1970 -- present )
Conference Champions Division Champions Wild Card Berth Season Team League Conference Division Regular season Postseason Results Awards Head coaches Finish Wins
Losses Ties 1960 1960 NFL Western 7th 0 11 Tom Landry 1961 1961 NFL Eastern
</item 2>

<item 3>
List of Dallas Cowboys seasons
NFL Western 7th 0 11 Tom Landry 1961 1961 NFL Eastern 6th 9 Tom Landry 1962 1962 NFL Eastern 5th 5 8 Tom Landry 1963 1963 NFL Eastern 5th 10 0 Tom Landry 1964
1964 NFL Eastern 5th 5 8 Tom Landry 1965 1965 NFL Eastern 2nd 7 7 0 Tom Landry 1966 1966 NFL Eastern 1st 10 Lost NFL Championship Game ( Packers ) 34 -- 27 Tom
Landry ( COY ) Tom Landry 1967 1967 NFL Eastern Capitol 1st 9 5 0 Won Conference Playoffs ( Browns ) 52 -- 14 Lost NFL Championship Game ( Packers ) 21 -- 17
Tom Landry 1968 1968 NFL Eastern Capitol 1st 12 0 Lost Conference Playoffs ( Browns ) 31 -- 20 Tom Landry 1969 1969 NFL Eastern Capitol 1st 11 Lost Conference
Playoffs ( Browns ) 38 -- 14 Calvin Hill ( OROY ) Tom Landry
</item 3>

<item 4>
Founded in 1960, the Dallas Cowboys’ season history through 2017 includes five Super Bowl victories (VI, XII, XXVII, XXVIII and XXX) and three Super Bowl
losses. They made 31 postseason appearances, reached 14 NFC Championship Games and recorded 20 consecutive winning seasons. Their strongest eras were 1966–85
and 1991–96, including three Super Bowl wins in the latter period. Early struggles included an 0–11–1
</item 4>

<item 5>
List of Dallas Cowboys seasons
References ( edit ) `` Dallas Cowboys History '' . CBS Sportsline . Retrieved January 2007 . Check date values in : access - date = ( help ) `` NFL.com --
History -- Yearly Standings '' . National Football League Official website . Retrieved January 12 , 2008 . `` Pro Football Hall of Fame -- Dallas Cowboys '' .
Pro Football Hall of Fame Website . Retrieved January 12 , 2008 . `` Dallas Cowboys ( 1960 -- ) '' . databasefootball.com . Archived from the original on
January 19 , 2008 . Retrieved January 12 , 2008 . `` Dallas Cowboys ( 1960 -- Present ) '' . Sports E-Cyclopedia . Retrieved January 12 , 2008 . `` Dallas
Cowboys History '' . JT-SW.com . Retrieved January 12 , 2008 . `` History -- Dallas Cowboys '' . Hickoksports.com . Retrieved January 12 , 2008 . `` Franchise
page -- Dallas Cowboys '' . Pro football reference.com . Retrieved April 14 , 2012 .
</item 5>

<item 6>
List of Dallas Cowboys seasons
Pro football reference.com . Retrieved April 14 , 2012 . `` Dallas Cowboys Live -- Dallas Cowboys '' . cowboysgames.net . Retrieved July 1 , 2016 . Dallas
Cowboys Founded in 1960 Based in Arlington , Texas Headquartered in Frisco , Texas Franchise Franchise History Coaches Players Seasons Expansion draft Draft
history Starting quarterbacks First - round draft picks The Ford Center at The Star Stadiums Cotton Bowl Texas Stadium AT&T Stadium Culture NFL on Thanksgiving
Day America 's Team Cheerleaders Doomsday Defense Crazy Ray Rowdy Jerry Jones Black Sunday ( film ) King of the Hill Lore Tom Landry Tex Schramm Captain
Comeback Ice Bowl Hail Mary The Catch Herschel Walker trade Dirty Dozen Ring of Honor Bounty Bowl series Rivalries New York Giants Philadelphia Eagles
Washington Redskins Green Bay Packers San Francisco 49ers Pittsburgh Steelers Houston Oilers / Texans Division championships ( 23 ) 1967 1968 1969 1970 1971
1972 1973 1976 1977 1978 1979 1981 1985 1992 1993 1994 1995 1998 2007
</item 6>

<item 7>
List of Dallas Cowboys seasons
They also played in and lost Super Bowl V , X , and XIII . The franchise has experienced two major periods of continued success in their history . The first
period of success came from 1966 -- 1985 when the Cowboys played in the postseason 18 times . During this period , they played in two NFL Championships and five
Super Bowls , winning two of them , winning a total of 20 playoff games . The second period of success was between 1991 -- 1996 when the Cowboys captured five
straight NFC East Division titles and won three Super Bowls going 11 -- 2 in the postseason . The Cowboys have also experienced failure in their history . The
most notable period of failure was from their 1960 inaugural season to 1965 , during which the Cowboys did not have a single postseason appearance . They did
not win a single game during their first season , compiling an 0 -- 11 -- 1 record that is still the worst in franchise history . Also , they did not have a
single winning record in this period .
</item 7>

<item 8>
List of Dallas Cowboys seasons
Conference Playoffs ( Browns ) 38 -- 14 Calvin Hill ( OROY ) Tom Landry 1970 1970 NFL NFC East 1st 10 0 Won Divisional Playoffs ( Lions ) 5 -- 0 Won Conference
Championship ( 49ers ) 17 -- 10 Lost Super Bowl V ( Colts ) 16 -- 13 Chuck Howley ( SB MVP ) Tom Landry 1971 1971 NFL NFC East 1st 11 0 Won Divisional Playoffs
( Vikings ) 20 -- 12 Won Conference Championship ( 49ers ) 14 -- 3 Won Super Bowl VI ( 1 ) ( Dolphins ) 24 -- 3 Roger Staubach ( SB MVP ) Tom Landry 1972 1972
NFL NFC East 2nd 10 0 Won Divisional Playoffs ( 49ers ) 30 -- 28 Lost Conference Championship ( Redskins ) 26 -- 3 Tom Landry 1973 1973 NFL NFC East 1st 10 0
Won Divisional Playoffs ( Rams ) 27 -- 26 Lost Conference Championship ( Vikings ) 27 -- 10 Tom Landry NFL NFC East 3rd 8
</item 8>

<item 9>
List of Dallas Cowboys seasons
record ( 1960 -- 2017 ) 5 NFL Championships , 10 Conference Championships , 22 Divisional Championships Footnotes ( edit ) Jump up ^ `` 1960 Dallas Cowboys '' .
Dallas Cowboys ' Official Website . Archived from the original on 2007 - 12 - 29 . Retrieved 2008 - 01 - 12 . ^ Jump up to : `` Dallas Cowboys ' Championship
History '' . NFLTeamHistory.com . Retrieved 2008 - 01 - 12 . ^ Jump up to : `` Dallas Cowboys Championship History '' . NFLTeamHistory.com . Retrieved 2008 - 01
- 28 . ^ Jump up to : `` Dallas Cowboys History '' . CBS Sports . Retrieved 2008 - 01 - 27 . ^ Jump up to : `` Dallas Cowboys Franchise History '' .
SportsEncyclopedia.com . Retrieved 2011 - 12 - 17 . Jump up ^ The 1967 NFL season marks the first season in the league 's history where the league was divided
into two conferences which were subdivided into two divisions .
</item 9>

<item 10>
List of Dallas Cowboys seasons
0 Lost Super Bowl XIII ( Steelers ) 35 -- 31 Tom Landry 1979 1979 NFL NFC East 1st 11 5 0 Lost Divisional Playoffs ( Rams ) 21 -- 19 Tom Landry 1980 1980 NFL
NFC East 2nd 12 0 Won Wild Card Playoffs ( Rams ) 34 -- 17 Won Divisional Playoffs ( Falcons ) 30 -- 27 Lost Conference Championship ( Eagles ) 20 -- 7 Tom
Landry 1981 1981 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Buccaneers ) 38 -- 0 Lost Conference Championship ( 49ers ) 28 -- 27 Tom Landry 1982 1982 NFL
NFC 2nd 6 0 Won Wild Card Playoffs ( Buccaneers ) 30 -- 17 Won Divisional Playoffs ( Packers ) 37 -- 26 Lost Conference Championship ( Redskins ) 31 -- 17 Tom
Landry NFL NFC East 2nd 12 0 Lost Wild Card Playoffs ( Rams ) 24 -- 17 Tom Landry 1984 1984 NFL NFC East 4th 9 7
</item 10>

<item 11>
List of Dallas Cowboys seasons
NFC East 3rd 8 8 0 Jason Witten ( WP MOY ) Jason Garrett 2013 2013 NFL NFC East 2nd 8 8 0 Jason Garrett 2014 2014 NFL NFC East 1st 12 0 Won Wild Card Playoffs (
Lions ) 24 -- 20 Lost Divisional Playoffs ( Packers ) 26 -- 21 DeMarco Murray ( OPOY ) Jason Garrett 2015 2015 NFL NFC East 4th 12 0 Jason Garrett 2016 2016 NFL
NFC East 1st 13 0 Lost Divisional Playoffs ( Packers ) 34 -- 31 Dak Prescott ( OROY ) Jason Garrett ( COY ) Jason Garrett 2017 2017 NFL NFC East 2nd 9 7 0 Jason
Garrett Total 502 374 6 All - time regular season record ( 1960 -- 2017 ) 34 27 0 All - time postseason record ( 1960 -- 2017 ) 536 401 6 All - time regular
season and postseason record ( 1960 -- 2017 ) 5 NFL Championships , 10 Conference Championships ,
</item 11>

<item 12>
List of Dallas Cowboys seasons
Barry Switzer NFL NFC East 1st 10 6 0 Won Wild Card Playoffs ( Vikings ) 40 -- 15 Lost Divisional Playoffs ( Panthers ) 26 -- 17 Barry Switzer 1997 1997 NFL NFC
East 4th 6 10 0 Barry Switzer 1998 1998 NFL NFC East 1st 10 6 0 Lost Wild Card Playoffs ( Cardinals ) 20 -- 7 Chan Gailey 1999 1999 NFL NFC East 2nd 8 8 0 Lost
Wild Card Playoffs ( Vikings ) 27 -- 10 Chan Gailey 2000 2000 NFL NFC East 4th 5 11 0 Dave Campo 2001 2001 NFL NFC East 5th 5 11 0 Dave Campo 2002 2002 NFL NFC
East 4th 5 11 0 Dave Campo 2003 2003 NFL NFC East 2nd 10 6 0 Lost Wild Card Playoffs ( Panthers ) 29 -- 10 Bill Parcells NFL NFC East 3rd 6 10 0 Bill Parcells
2005 2005 NFL
</item 12>

<item 13>
List of Dallas Cowboys seasons
List of Dallas Cowboys seasons - wikipedia List of Dallas Cowboys seasons Jump to : navigation , search For complete team history , see History of the Dallas
Cowboys . This article is a list of seasons completed by the Dallas Cowboys American football franchise of the National Football League ( NFL ) . The list
documents the season - by - season records of the Cowboys ' franchise from 1960 to present , including postseason records , and league awards for individual
players or head coaches . The Cowboys franchise was founded in 1960 as an expansion team . The team has earned 31 postseason appearances , tied for second place
with the Pittsburgh Steelers , the longest consecutive streak of winning seasons with 20 , the second-most appearances in the NFC Championship Game ( 14 ,
behind the San Francisco 49ers ' 15 ) and the second-most Super Bowl appearances ( 8 with the Denver Broncos and Steelers ) . The Cowboys have played for 10 NFL
Championships and have won 5 , all five being Super Bowls . The Cowboys won Super Bowl VI , XII , XXVII , XXVIII and XXX . They also played in and lost Super
Bowl V , X , and XIII .
</item 13>

<item 14>
List of Dallas Cowboys seasons
East 3rd 6 10 0 Bill Parcells 2005 2005 NFL NFC East 3rd 9 7 0 Bill Parcells 2006 2006 NFL NFC East 2nd 9 7 0 Lost Wild Card Playoffs ( Seahawks ) 21 -- 20 Bill
Parcells 2007 2007 NFL NFC East 1st 13 0 Lost Divisional Playoffs ( Giants ) 21 -- 17 Greg Ellis ( CBPOY ) Wade Phillips 2008 2008 NFL NFC East 3rd 9 7 0 Wade
Phillips 2009 2009 NFL NFC East 1st 11 5 0 Won Wild Card Playoffs ( Eagles ) 34 -- 14 Lost Divisional Playoffs ( Vikings ) 34 -- 3 Wade Phillips NFL NFC East
3rd 6 10 0 Wade Phillips ( 1 -- 7 ) Jason Garrett ( 5 -- 3 ) 2011 2011 NFL NFC East 3rd 8 8 0 Jason Garrett 2012 2012 NFL NFC East 3rd 8 8 0 Jason Witten ( WP
MOY ) Jason
</item 14>

<item 15>
List of Dallas Cowboys seasons
Playoffs ( Eagles ) 34 -- 10 Won Conference Championship ( 49ers ) 30 -- 20 Won Super Bowl XXVII ( 3 ) ( Bills ) 52 -- 17 Troy Aikman ( SB MVP ) Jimmy Johnson
1993 1993 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Packers ) 27 -- 17 Won Conference Championship ( 49ers ) 38 -- 21 Won Super Bowl XXVIII ( 4 ) ( Bills
) 30 -- 13 Emmitt Smith ( MVP , SB MVP ) Jimmy Johnson 1994 1994 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Packers ) 35 -- 9 Lost Conference Championship
( 49ers ) 38 -- 28 Barry Switzer 1995 1995 NFL NFC East 1st 12 0 Won Divisional Playoffs ( Eagles ) 30 -- 11 Won Conference Championship ( Packers ) 38 -- 27
Won Super Bowl XXX ( 5 ) ( Steelers ) 27 -- 17 Larry Brown ( SB MVP ) Barry Switzer NFL NFC East 1st 10 6 0 Won Wild Card Playoffs
</item 15>

<item 16>
List of Dallas Cowboys seasons
1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 Championship seasons in bold Dallas Cowboys seasons
1960 1961 1962 1963 1964 1965 1966 1967 1968 1969 1970 1971 1972 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995
1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Bold indicates Super Bowl victory Italics indicates Super
Bowl appearance NFL team season lists American Football Conference AFC East AFC North AFC
</item 16>

<item 17>
List of Dallas Cowboys seasons
Jump up ^ At the end of the 1991 season , the Cowboys and the Bears finished the season with identical 11 -- 5 records . Using the NFL 's tie - breaking
procedures , Chicago was the first NFC Wild Card based on better conference record than Dallas . Jump up ^ At the end of the 1996 season , the Cowboys and the
Eagles finished the season with identical 10 -- 6 records . Using the NFL 's tie - breaking procedures , Dallas finished ahead of Philadelphia in the NFC East
based on better record against common opponents . Jump up ^ At the end of the 1999 season , the Cowboys , Lions , and the Panthers finished the season with
identical 8 -- 8 records . Using the NFL 's tie - breaking procedures , Dallas was the second NFC Wild Card based on a better record than Detroit against common
opponents and a better conference record than Carolina . Jump up ^ At the end of the 2009 season , the Cowboys and the Eagles finished with identical 11 -- 5
records . Using the NFL 's tie - breaking procedures , Dallas finished ahead of Philadelphia in the NFC East based on better head - to - head record .
</item 17>

<item 18>
List of Dallas Cowboys seasons
1992 1993 1994 1995 1998 2007 2009 2014 2016 Conference championships ( 10 ) 1966 1967 1970 1971 1977 1978 1992 1993 1995 League Championships ( 5 ) 1971 ( VI )
1977 ( XII ) 1992 ( XXVII ) 1993 ( XXVIII ) 1995 ( XXX ) Media Broadcasters Radio network KRLD - FM Brad Sham Babe Laufenberg Current league affiliations League
: National Football League Conference : National Football Conference Division : East Division Seasons ( 58 ) 1960 1961 1962 1963 1964 1965 1966 1967 1968 1969
1970 1971 1972 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000
</item 18>

<item 19>
List of Dallas Cowboys seasons
Up to 1967 , the league was either divided into two divisions , two conferences , or neither . Jump up ^ At the end of the 1973 season , the Cowboys and the
Redskins finished the season with identical 10 -- 4 records . Using the NFL 's tie - breaking procedures , Dallas finished ahead of Washington in the NFC East
based on better point differential in head - to - head games . Jump up ^ For the 1978 season , the NFL expanded from a 14 - game season to a 16 - game season .
Jump up ^ At the end of the 1978 season , the Cowboys and the Los Angeles Rams finished the season with identical 12 -- 4 records . Using the NFL 's tie -
breaking procedures , Los Angeles was the top NFC seed over Dallas based on a better head - to - head record . Jump up ^ At the end of the 1979 season , the
Cowboys and the Eagles finished the season with identical 11 -- 5 records . Using the NFL 's tie - breaking procedures , Dallas finished ahead of Philadelphia
in the NFC East based on a better conference record .
</item 19>

<item 20>
List of Dallas Cowboys seasons
Jump up ^ At the end of the 1980 season , the Cowboys and the Eagles finished the season with identical 12 -- 4 records . Using the NFL 's tie - breaking
procedures , Philadelphia finished ahead of Dallas in the NFC East based on better net points in division games . Jump up ^ The 1982 NFL season was shortened
from 16 games per team to 9 games because of a players ' strike . The NFL adopted a special 16 - team playoff tournament ; eight teams from each conference were
seeded 1 -- 8 , and division standings were ignored . Jump up ^ At the end of the 1985 season , the Cowboys , Redskins , and the Giants finished the season with
identical 10 -- 6 records . Using the NFL 's tie - breaking procedures , Dallas finished ahead of New York and Washington based on a better head - to - head
record . Jump up ^ The 1987 NFL season was shortened from 16 games per team to 15 games because of a players ' strike . Games to be played during the third week
of the season were canceled , and replacement players were used to play games from weeks 4 through 6 .
</item 20>
=== END ITEM id=5f2c8585a5009359 ===

=== ITEM id=a50e9b7693fc6633 ===
Gold sentences and facts:
Sentence 0: The Basset Bleu de Gascogne (] ), also known as the Blue Gascony Basset, is a long-backed, short legged breed of dog of the hound type.
  Fact 0.0: The Basset Bleu de Gascogne is also known as the Blue Gascony Basset.
  Fact 0.1: The Basset Bleu de Gascogne is a long-backed, short-legged breed of dog.
  Fact 0.2: The Basset Bleu de Gascogne is a dog of the hound type.
Sentence 1:  A French native breed, it is rare outside of its homeland.
  Fact 1.0: The Basset Bleu de Gascogne is a French native breed.
  Fact 1.1: The Basset Bleu de Gascogne is rare outside of its homeland.
Sentence 2: The Bulldog is a medium-sized breed of dog commonly referred to as the English Bulldog or British Bulldog.
  Fact 2.0: The Bulldog is a medium-sized breed of dog.
  Fact 2.1: The Bulldog is commonly referred to as the English Bulldog.
  Fact 2.2: The Bulldog is commonly referred to as the British Bulldog.

Retrieved items:
<item 1>
Greater Swiss Mountain Dog
The Greater Swiss Mountain Dog (German: "Grosser Schweizer Sennenhund" or French: "Grand Bouvier Suisse" ) is a dog breed which was developed in the Swiss Alps.

 The name "Sennenhund" refers to people called "Senn" or "Senner", dairymen and herders in the Swiss Alps.

 Greater Swiss Mountain Dogs are almost certainly the result of indigenous dogs mating with large mastiff types brought to Switzerland by foreign settlers.

 At one time, the breed was believed to have been among the most popular in Switzerland.

 It was assumed to have almost died out by the late 19th century, since its work was being done by other breeds or machines, but was rediscovered in the early
1900s.
</item 1>

<item 2>
Belgian Shepherd
The Belgian Shepherd (also known as the Belgian Sheepdog or Chien de Berger Belge) is a breed of medium-to-large-sized herding dog.

 It originated in Belgium and is similar to other sheep herding dogs from that region, including the Dutch Shepherd, the German Shepherd, the Briard, and
others.

 Four types have been identified by various registries as separate breeds or varieties: Groenendael, Laekenois, Tervuren, and Malinois.
</item 2>

<item 3>
Picardy Spaniel
The Picardy Spaniel is a breed of dog developed in France for use as a gundog.

 It is related to the Blue Picardy Spaniel, and still has many similarities, but the Picardy Spaniel is the older of the two breeds.

 It is thought to be one of the two oldest continental spaniel breeds and was favoured by the French nobility, remaining popular for hunting after the French
Revolution due to its weather resistant coat that enabled it to hunt in a variety of conditions and terrain.

 However its popularity waned following the influx of English hunting breeds in the early 20th century.

 Slightly smaller than an English Setter but larger than most of its spaniel cousins, it has no major health issues although as with many breeds with pendulous
ears, it can be prone to ear infections.
</item 3>

<item 4>
Ariegeois
The Ariegeois is a breed of dog from the "département" of Ariège in the Midi-Pyrenées region of southern France.

 It is a medium-sized pack-hunting scenthound deriving from crossing of Grand Bleu de Gascogne and Grand Gascon-Saintongeois hounds with local Briquet dogs.

 It is used both as a courser and for driving game to waiting guns.

 While most successful with hares, it is also used for hunting deer and boar.

 It is distinguished by its friendly nature with other hounds and affection for human companions.
</item 4>

<item 5>
Landes de Gascogne Regional Natural Park
Landes de Gascogne Regional Natural Park (French: "Parc naturel régional des Landes de Gascogne") is a protected area of pine forest, wetland and oceanic
coastline located in the Aquitaine region of southwestern France.
</item 5>

<item 6>
Grand Bleu de Gascogne
The Grand Bleu de Gascogne (FCI No.22) is a breed of dog of the scenthound type, originating in France and used for hunting in packs.

 Today's breed is the descendant of a very old type of large hunting dog, and is an important breed in the ancestry of many other hounds.
</item 6>

<item 7>
Griffon Bleu de Gascogne
The Griffon Bleu de Gascogne (FCI No.32) Is a breed of dog of the scenthound type, originating in France, and is a versatile hunting dog, used on small and
large game, in packs or individually.

 The Griffon Bleu de Gascogne has a speckled, rough coat.
</item 7>

<item 8>
Chien Français Tricolore
The Chien Français Tricolore (FCI No.219) translated into English as the French Tricolour Hound, is a breed of dog of the scenthound type, originating in
France.

 The breed is used for hunting in packs.
</item 8>

<item 9>
Grand Anglo-Français Blanc et Noir
The Grand Anglo-Français Blanc et Noir (FCI No.323) translated into English as the Great Anglo-French White and Black Hound, is a breed of dog used in hunting
as a scenthound, usually in packs.

 It is one of the Anglo-French hound breeds which were created by crossing French scenthounds with English (Anglo) Foxhounds.
</item 9>

<item 10>
Petit Bleu de Gascogne
The Petit Bleu de Gascogne (FCI No.31) Is a breed of dog of the scenthound type, originating in France and used for hunting in packs.

 Today's breed is the descendant of a very old type of large hunting dog.

 The Petit Bleu de Gascogne is not a small (petite) dog, the name comes from its use on small game.
</item 10>

<item 11>
Chien Français Blanc et Orange
The Chien Français Blanc et Orange (FCI No.316) is a breed of dog of the scenthound type, originating in France.

 The breed is used for hunting in packs and descends from the old Hound of Saintonge type of large hunting dog.
</item 11>

<item 12>
Côtes de Gascogne
Côtes de Gascogne is a wine-growing district in Gascony producing principally white wine.

 It is mainly located in the département of the Gers in the French region Midi-Pyrénées, and it belongs to the wine region South West France.

 The designation Côtes de Gascogne is used for a "Vin de Pays" ("country wine") produced in the Armagnac area.

 The decree of 13 September 1968 created the difference between a "Vin de Pays" and simpler table wine, the so-called "Vin de table".

 The designation "Côtes de Gascogne" obliges the producers to respect the stricter rules and production standards, which were adopted with the decree of 25
January 1982.
</item 12>

<item 13>
Gros Manseng
Gros Manseng (sometimes translated: Large Manseng, rarely "Big Manseng") is a white wine grape variety that is grown primarily in South West France, and is part
of the Manseng family.

 It produces dry wines in the Jurançon and Béarn regions of Southwest France.

 In Gascony it is permitted in the Pacherenc du Vic-Bilh "Appellation d'origine contrôlée" (AOC), in the Côtes de Gascogne and in the Floc de Gascogne.
</item 13>

<item 14>
Grand Anglo-Français Blanc et Orange
The Grand Anglo-Français Blanc et Orange (FCI No.324) translated into English as the Great Anglo-French White and Orange Hound, is a breed of dog used in
hunting as a scenthound, usually in packs.

 It is one of the Anglo-French hound breeds which were created by crossing French scenthounds with English (Anglo) foxhounds.
</item 14>

<item 15>
Bulldog
The Bulldog is a medium-sized breed of dog commonly referred to as the English Bulldog or British Bulldog.

 Other scent-hound breeds include the Small Greek Domestic Dog, Irish Wolfhound, Bluetick Coonhound, Finnish Lapphund, and the Basset Hound.

 The Bulldog is a muscular, hefty dog with a wrinkled face and a distinctive pushed-in nose.

 The American Kennel Club (AKC), The Kennel Club (UK), and the United Kennel Club (UKC) oversee breeding records.

 Bulldogs were the fourth most popular purebreed in the US in 2007 according to the American Kennel Club.
</item 15>

<item 16>
Braque Francais
The Braques français are hunting dogs, from a very old type of gun dog used for pointing the location of game birds for a hunter.

 There are two breeds of Braque français, both from the south of France, the Braque français, type Gascogne (French Pointing Dog - Gascogne type, larger size)
and the Braque français, type Pyrénées (French Pointing Dog - Pyrenean type, smaller size) They are popular hunting dogs in France, but are seldom seen
elsewhere.
</item 16>

<item 17>
Floc de Gascogne
The Floc de Gascogne is a regional apéritif from the Côtes de Gascogne and Armagnac regions of Sud-Ouest wine region of France.

 It is a "vin de liqueur" fortified with armagnac, the local brandy.

 It has had "Appellation d'origine contrôlée" status since 1990.
</item 17>

<item 18>
Chien Français Blanc et Noir
The Chien Français Blanc et Noir (FCI No.220) translated into English as the French White and Black Hound, is a breed of dog of the scenthound type, originating
in France.

 The breed is used for hunting in packs and descends from the old Hound of Saintonge type of large hunting dog.
</item 18>

<item 19>
Basset Bleu de Gascogne
The Basset Bleu de Gascogne (] ), also known as the Blue Gascony Basset, is a long-backed, short legged breed of dog of the hound type.

 The breed originated in the Middle Ages, descended from the Grand Bleu de Gascogne.

 It nearly became extinct around the early 19th century; its salvation was attributed to one Alain Bourbon.

 A French native breed, it is rare outside of its homeland.

 It is recognized internationally by the Fédération Cynologique Internationale, in the UK by The Kennel Club, and by the United Kennel Club in the United
States.

 The "bleu" of its name is a reference to its coat which has a ticked appearance.
</item 19>

<item 20>
Guatemalan Dogo
Guatemalan Dogo ("Dogo Guatemalteco"), formerly known as the Guatemalan Bull Terrier ("Bullterrier Guatemalteco"), and Guatemalan Mastiff, is a Molosser-type
dog breed originating in Guatemala.

 It is neither recognized by the Fédération Cynologique Internationale (FCI) nor the American Kennel Club (AKC).

 However, it has the official national recognition of the Asociación Canofila Guatemalteca (ACANGUA) where it belongs to the Group 2.2.1 - Mastiffs.

 As the unique breed originating in Guatemala, it is also the national dog of the country.

 Nowadays it has spread to various other countries, such as the USA.
</item 20>
=== END ITEM id=a50e9b7693fc6633 ===

=== ITEM id=c37488951bf888f1 ===
Gold sentences and facts:
Sentence 0: Akademisches Kunstmuseum (English:Academic Art Museum) is an art museum in Bonn, Germany.
  Fact 0.0: Akademisches Kunstmuseum is also known in English as the Academic Art Museum.
  Fact 0.1: Akademisches Kunstmuseum is an art museum.
  Fact 0.2: Akademisches Kunstmuseum is located in Bonn, Germany.
Sentence 1: The Federal City of Bonn (] ) is a city on the banks of the Rhine in the German state of North Rhine-Westphalia, with a population of over 300,000.
  Fact 1.0: The Federal City of Bonn is a city.
  Fact 1.1: The Federal City of Bonn is on the banks of the Rhine.
  Fact 1.2: The Federal City of Bonn is in the German state of North Rhine-Westphalia.
  Fact 1.3: The Federal City of Bonn has a population of over 300,000.

Retrieved items:
<item 1>
Salzkammergut
The Salzkammergut is a resort area located in Austria.

 It stretches from the City of Salzburg eastwards along the Austrian Alpine Foreland and the Northern Limestone Alps to the peaks of the Dachstein Mountains,
spanning the federal states of Upper Austria, Salzburg, and Styria.

 The main river of the region is the Traun, a right tributary of the Danube.

 The name "Salzkammergut" literally means "Estate of the Salt Chamber" and derives from the Imperial Salt Chamber, the authority charged with running the
precious salt mines of the Habsburg Monarchy.

 It is a UNESCO World Heritage Site.
</item 1>

<item 2>
Croatian Natural History Museum
The Croatian Natural History Museum (Croatian: "Hrvatski prirodoslovni muzej" ) is the oldest and biggest natural history museum and the main body for natural
history research, preservation and collection in Croatia.

 Located on Dimitrije Demeter Street in Gornji Grad, one of the oldest neighbourhoods of the Croatian capital Zagreb, it owns one of the biggest museum
collections in Croatia, with over 2 million artefacts, including over 1.1 million animal specimens.

 It was founded in 1846 as the "National Museum".

 The National Museum was later split up into five museums, three of which were in 1986 merged as departments of the newly named Croatian Natural History Museum.

 The museum contains a large scientific library open to the public, and publishes the first Croatian natural history scientific journal, "Natura Croatica".
</item 2>

<item 3>
National Museum, Kraków
The National Museum in Kraków (Polish: "Muzeum Narodowe w Krakowie" ), popularly abbreviated as MNK, established in 1879, is the main branch of Poland's
National Museum, which has several independent branches with permanent collections around the country.

 The Museum consists of 21 departments which are divided by art period; 11 galleries, 2 libraries, and 12 conservation workshops.

 It holds some 780,000 art objects, spanning from classical archeology to modern art, with special focus on Polish painting.

<ref name="culture.pl/muzea"> </ref><ref name="muzeum/Zbiory"> </ref>
</item 3>

<item 4>
Imperial War Museum (disambiguation)
The Imperial War Museum is a British national museum organisation with branches at five locations in England.
</item 4>

<item 5>
Akademisches Kunstmuseum
Akademisches Kunstmuseum (English:Academic Art Museum) is an art museum in Bonn, Germany.

 It is the oldest museum in Bonn and houses the antique collection of the University of Bonn with more than 500 antique statues and reliefs, and over 2,000
originals.

 It is located in a neoclassical building at the southern end of the Hofgarten, near the Electoral Palace.
</item 5>

<item 6>
Artscape (festival)
Artscape is an annual art festival held in the Mount Royal neighborhood of Baltimore, Maryland in July.

 Since its first annual event in 1982, it has become the largest free arts festival in America.

 It has boasted acts such as Ray Charles, Aretha Franklin, and Matisyahu in the past, attracting over 350,000 people from the city, and surrounding areas.

 Film programming during Artscape is provided by Maryland Film Festival.

 There are artists in a variety of visual and performing media.

 Events are free and open to the public.
</item 6>

<item 7>
University of Copenhagen
The University of Copenhagen (UCPH) (Danish: "Københavns Universitet" ) is the oldest university and research institution in Denmark.

 Founded in 1479 as a studium generale, it is the second oldest institution for higher education in Scandinavia after Uppsala University (1477).

 The university has 23,473 undergraduate students, 17,398 postgraduate students, 2,968 doctoral students and over 9,000 employees.

 The university has four campuses located in and around Copenhagen, with the headquarters located in central Copenhagen.

 Most courses are taught in Danish; however, many courses are also offered in English and a few in German.

 The university has several thousands of foreign students, about half of whom come from Nordic countries.
</item 7>

<item 8>
Estonian Sports Museum
The Estonian Sports and Olympic Museum, founded in 1963 and modernised in 2001, is the largest sports museum in the Baltic states.

 The museum is located on Rüütli street in Tartu, Estonia and the museum has a small outpost in Otepää that concentrates on the Winter sports.

 Before 2016, Estonian Sports and Olympic Museum was named Estonian Sports Museum.
</item 8>

<item 9>
Harris Museum
The Harris Museum, Art Gallery & Preston Free Public Library is a Grade I listed museum building in Preston.
</item 9>

<item 10>
Bonn
The Federal City of Bonn (] ) is a city on the banks of the Rhine in the German state of North Rhine-Westphalia, with a population of over 300,000.

 About 24 km south-southeast of Cologne, Bonn is in the southernmost part of the Rhine-Ruhr region, Germany's largest metropolitan area, with over 11 million
inhabitants.
</item 10>

<item 11>
National Museum of Poland
"National Museum of Poland" is the common name for several of the country's largest and most notable museums. Poland's National Museum comprises several
independent branches, each operating a number of smaller museums.

 The main branch is the National Museum in Kraków (Polish: "Muzeum Narodowe w Krakowie" ), established in 1879 with permanent collections consisting of several
hundred thousand items – kept in big part at the Main Building (along the 3 Maja St.), but also in the eight of its divisions around the city.
</item 11>

<item 12>
Alutiiq Museum
The Alutiiq Museum or Alutiiq Museum and Archaeological Repository is a non-profit museum and cultural center dedicated to preserving and sharing the cultural
traditions of the Koniag Alutiiq branch of Sugpiaq ~ Alutiiq of the Alaska Native people.

 The museum is a state-of-the-art facility and is located on the first floor of the "Alutiiq Center" of Kodiak, Alaska.

 Alutiiq Museum is one of three museums in Kodiak.

 The museum is the seventh museum in Alaska and the second "tribal museum" in the United States to be accredited.

 The museum provides tours of its exhibits, laboratory and collections storage facilities to educational groups.

 The museum will accept materials relevant to the prehistoric, historic, and contemporary cultural history of the Native peoples who settled the Koniag Alutiiq
Nation.

 Such materials include, but are not limited to, archaeological, ethnological, photographic, film, audio, archival, and natural history specimens.
</item 12>

<item 13>
Alutiiq Museum
This cultural center features a gallery, storage for more than 190,000 local artifacts, including faunal materials, ethnobotanical samples, sediment samples,
field notes, photographs, and maps and a research laboratory.

 The Alutiiq Museum is a small repository, but we care for a very large collection with nearly 250,000 items.

 As a newly founded institution, the Alutiiq Museum sought to develop its policies and practices in professional ways.

 The Alutiiq Museum also uses its collections for community-building among the Alutiiq.

 The Alutiiq Museum is supported and governed by the Alutiiq Heritage Foundation and is dedicated to preserving and sharing Alutiiq heritage.
</item 13>

<item 14>
Lake Worth Historical Museum
The Lake Worth Historical Museum was established to serve as the repository to preserve the history and culture of the city of Lake Worth, Florida by
collecting, organizing and exhibiting artifacts, books, photographs, and other materials which record the development of Lake Worth and the cultural history of
the immediate surrounding area.

 The museum is located on the second floor of the Old Lake Worth City Hall at 414 Lake Avenue and is currently open on Wednesday and Friday from 1:00-4:00p.m.
</item 14>

<item 15>
Animal Demography Unit
The Animal Demography Unit (ADU) is a formally recognized research unit of the University of Cape Town (UCT) located within the Department of Biological
Sciences of UCT.

 (The Department of Biological Sciences was formed from the merger of the Department of Botany and the Department of Zoology at the start of the 2013 academic
year).

 The Animal Demography Unit, popularly known as the ADU, was responsible for the management of the First and Second Southern African Bird Atlas Projects SABAP1
and SABAP2.

 The unit has submitted over eight million georeferenced biodiversity records to GBIF.
</item 15>

<item 16>
University of California, Santa Barbara Library
The University of California, Santa Barbara Library is the university library system of the University of California, Santa Barbara in Santa Barbara,
California.

 The Library includes four facilities: Two libraries (the Main Library and the Music Library) and two annexes (Annex I and Annex II).

 The library has some three million print volumes, 30,000 electronic journals, 34,450 e-books, 900,055 digitized items, five million cartographic items
(including some 467,000 maps and 3.2 million satellite and aerial images), more than 3.7 million pieces of microform, 167,500 sound recordings, and 4,100
manuscripts.

 The Library states that it holds 3.2 mi of manuscript and archival collections.

 According to data collected by the American Library Association, as of July 2010 the UC Santa Barbara Library holds the 99th largest library collection in
America, reporting 2,948,999 volumes.
</item 16>

<item 17>
Hans Aschenborn
Hans Anton Aschenborn (1 February 1888 – 10 April 1931) was a renowned animal painter of African wildlife.

 He worked both in Germany and in southern Africa.

 His work is featured in the older German Thieme-Becker or Saur art encyclopedia.

 A Master of Arts thesis by Karin Skawran concerning the graphic works of Hans Anton Aschenborn was published in the South African art and culture periodical,
"Lantern" in 1965.)

 In 1963 the University of Pretoria published a book about Aschenborn as an artist entitled, "Hans Anton Aschenborn : Mens en Kunstenaar".

 In 1970 another one followed by the Pretoria Art Museum (South Africa).

 Other publications on Aschenborn feature his etchings and linocuts.
</item 17>

<item 18>
The Sports Museum
The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.

 The museum was founded in 1977 in nearby Cambridge, Massachusetts before eventually moving to Boston to the Garden, which has been home to Celtics and Bruins
for twenty years.

 The museum's exhibits focus on the history of various sports in the Boston area, including the Boston Bruins, Boston Celtics, Boston Red Sox, New England
Patriots, Boston Marathon, New England Revolution, boxing, college sports, and others.

 The museum features diverse sports memorabilia, curiosities, and life-size sculptures of Bobby Orr, Larry Bird, Carl Yastrzemski and Ted Williams by Rhode
Island sculptor Armand LaMontagne.

 The museum is normally open daily between 10 AM and 4 PM, but may close when an event or game is scheduled in the Garden.

 It is located on a subway stop.
</item 18>

<item 19>
Palace of Music (Miskolc)
The Palace of Music ("Zenepalota") is a building in Bartók square, Miskolc, Hungary.

 It is the building of the Béla Bartók Secondary School and the Béla Bartók Music Institute (a faculty of the University of Miskolc.)

 The Palace was designed by Gyula Waelder in Neo-baroque style and was built between 1926 and 1927.

 The construction was financed from USA loans, just like that of the Hotel Palace in Lillafüred and the Market Hall on Búza tér.
</item 19>

<item 20>
List of Kerala cities by population
The article lists major cities in Kerala based on the total population in city corporations or municipalities and their outgrowths.

 This list is based on the latest census data.

 Population of cities after major mergers post to latest census are also included.
</item 20>
=== END ITEM id=c37488951bf888f1 ===
