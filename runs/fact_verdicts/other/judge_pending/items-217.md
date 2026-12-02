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

=== ITEM id=be040457b845806d ===
Gold sentences and facts:
Sentence 0: During the 1995 -- 96 season , Alan Shearer became the first player to score 100 Premier League goals , and holds the record for the fewest games taken to reach 100 , doing so in 124 appearances . He also holds the record for most goals scored in the Premier League . After Shearer , Harry Kane is the second - fastest to 100 goals , doing so in 141 games .
  Fact 0.0: During the 1995-96 season, Alan Shearer became the first player to score 100 Premier League goals.
  Fact 0.1: Alan Shearer holds the record for the fewest games taken to reach 100 goals.
  Fact 0.2: Alan Shearer reached 100 goals in 124 appearances.
  Fact 0.3: Alan Shearer holds the record for most goals scored in the Premier League.
  Fact 0.4: Harry Kane is the second-fastest player to reach 100 goals.
  Fact 0.5: Harry Kane reached 100 goals in 141 games.
Sentence 1: List of Premier League players with 100 or more goals Rank Player Position Premier League club ( s ) Goals Played Ratio Shearer , Alan Alan Shearer Blackburn Rovers , Newcastle United 260 441 0.59 Rooney , Wayne Wayne Rooney Everton , Manchester United 208 484 0.43 Cole , Andy Andy Cole Newcastle United , Manchester United , Blackburn Rovers , Fulham , Manchester City , Portsmouth 187 414 0.45 Lampard , Frank Frank Lampard MF West Ham United , Chelsea , Manchester City 177 609 0.29 Henry , Thierry Thierry Henry Arsenal 175 258 0.68 6 Fowler , Robbie Robbie Fowler Liverpool , Leeds United , Manchester City 163 379 0.43 7 Defoe , Jermain Jermain Defoe West Ham United , Portsmouth , Tottenham Hotspur , Sunderland , Bournemouth 162 485 0.33 8 Owen , Michael Michael Owen Liverpool , Newcastle United , Manchester United , Stoke City 150 326 0.46 9 Ferdinand , Les Les Ferdinand Queens Park Rangers , Newcastle United , Tottenham Hotspur , West Ham United , Leicester City , Bolton Wanderers 149 351 0.42 10 Sheringham , Teddy Teddy Sheringham Nottingham Forest , Tottenham Hotspur , Manchester United , Portsmouth , West Ham United 146 418 0.35 11 van Persie , Robin Robin van Persie Arsenal , Manchester United 144 280 0.51 12 Agüero , Sergio Sergio Agüero Manchester City 143 204 0.70 13 Hasselbaink , Jimmy Floyd Jimmy Floyd Hasselbaink Leeds United , Chelsea , Middlesbrough , Charlton Athletic 127 288 0.44 14 Keane , Robbie Robbie Keane Coventry City , Leeds United , Tottenham Hotspur , Liverpool , West Ham United , Aston Villa 126 349 0.36 15 Anelka , Nicolas Nicolas Anelka Arsenal , Liverpool , Manchester City , Bolton Wanderers , Chelsea , West Bromwich Albion 125 364 0.34 16 Yorke , Dwight Dwight Yorke Aston Villa , Manchester United , Blackburn Rovers , Birmingham City , Sunderland 123 375 0.33 17 Gerrard , Steven Steven Gerrard MF Liverpool 120 504 0.24 18 Wright , Ian Ian Wright Arsenal , West Ham United 113 213 0.53 19 Dublin , Dion Dion Dublin Manchester United , Coventry City , Aston Villa 111 312 0.36 20 Heskey , Emile Emile Heskey Leicester City , Liverpool , Birmingham City , Wigan Athletic , Aston Villa 110 516 0.21 21 Giggs , Ryan Ryan Giggs MF Manchester United 109 632 0.17 22 Crouch , Peter Peter Crouch Aston Villa , Southampton , Liverpool , Portsmouth , Tottenham Hotspur , Stoke City 107 454 0.23 22 Scholes , Paul Paul Scholes MF Manchester United 107 499 0.21 24 Bent , Darren Darren Bent Ipswich Town , Charlton Athletic , Tottenham Hotspur , Sunderland , Aston Villa , Fulham 106 276 0.38 25 Kane , Harry Harry Kane Tottenham Hotspur , Norwich City 104 149 0.70 26 Drogba , Didier Didier Drogba Chelsea 104 254 0.41 27 Lukaku , Romelu Romelu Lukaku West Bromwich Albion , Everton , Manchester United 101 216 0.47 28 Le Tissier , Matt Matt Le Tissier MF Southampton 100 270 0.37 Italics show players still playing professional football ; Bold shows players still playing in the Premier League .
  Fact 1.0: The list is of Premier League players with 100 or more goals.
  Fact 1.1: The table columns are rank, player, position, Premier League club(s), goals, games played, and ratio.
  Fact 1.2: Alan Shearer played for Blackburn Rovers and Newcastle United, scoring 260 goals in 441 games (ratio 0.59).
  Fact 1.3: Wayne Rooney played for Everton and Manchester United, scoring 208 goals in 484 games (ratio 0.43).
  Fact 1.4: Andy Cole played for Newcastle United, Manchester United, Blackburn Rovers, Fulham, Manchester City and Portsmouth, scoring 187 goals in 414 games (ratio 0.45).
  Fact 1.5: Frank Lampard (position MF) played for West Ham United, Chelsea and Manchester City, scoring 177 goals in 609 games (ratio 0.29).
  Fact 1.6: Thierry Henry played for Arsenal, scoring 175 goals in 258 games (ratio 0.68).
  Fact 1.7: Rank 6: Robbie Fowler played for Liverpool, Leeds United and Manchester City, scoring 163 goals in 379 games (ratio 0.43).
  Fact 1.8: Rank 7: Jermain Defoe played for West Ham United, Portsmouth, Tottenham Hotspur, Sunderland and Bournemouth, scoring 162 goals in 485 games (ratio 0.33).
  Fact 1.9: Rank 8: Michael Owen played for Liverpool, Newcastle United, Manchester United and Stoke City, scoring 150 goals in 326 games (ratio 0.46).
  Fact 1.10: Rank 9: Les Ferdinand played for Queens Park Rangers, Newcastle United, Tottenham Hotspur, West Ham United, Leicester City and Bolton Wanderers, scoring 149 goals in 351 games (ratio 0.42).
  Fact 1.11: Rank 10: Teddy Sheringham played for Nottingham Forest, Tottenham Hotspur, Manchester United, Portsmouth and West Ham United, scoring 146 goals in 418 games (ratio 0.35).
  Fact 1.12: Rank 11: Robin van Persie played for Arsenal and Manchester United, scoring 144 goals in 280 games (ratio 0.51).
  Fact 1.13: Rank 12: Sergio Aguero played for Manchester City, scoring 143 goals in 204 games (ratio 0.70).
  Fact 1.14: Rank 13: Jimmy Floyd Hasselbaink played for Leeds United, Chelsea, Middlesbrough and Charlton Athletic, scoring 127 goals in 288 games (ratio 0.44).
  Fact 1.15: Rank 14: Robbie Keane played for Coventry City, Leeds United, Tottenham Hotspur, Liverpool, West Ham United and Aston Villa, scoring 126 goals in 349 games (ratio 0.36).
  Fact 1.16: Rank 15: Nicolas Anelka played for Arsenal, Liverpool, Manchester City, Bolton Wanderers, Chelsea and West Bromwich Albion, scoring 125 goals in 364 games (ratio 0.34).
  Fact 1.17: Rank 16: Dwight Yorke played for Aston Villa, Manchester United, Blackburn Rovers, Birmingham City and Sunderland, scoring 123 goals in 375 games (ratio 0.33).
  Fact 1.18: Rank 17: Steven Gerrard (position MF) played for Liverpool, scoring 120 goals in 504 games (ratio 0.24).
  Fact 1.19: Rank 18: Ian Wright played for Arsenal and West Ham United, scoring 113 goals in 213 games (ratio 0.53).
  Fact 1.20: Rank 19: Dion Dublin played for Manchester United, Coventry City and Aston Villa, scoring 111 goals in 312 games (ratio 0.36).
  Fact 1.21: Rank 20: Emile Heskey played for Leicester City, Liverpool, Birmingham City, Wigan Athletic and Aston Villa, scoring 110 goals in 516 games (ratio 0.21).
  Fact 1.22: Rank 21: Ryan Giggs (position MF) played for Manchester United, scoring 109 goals in 632 games (ratio 0.17).
  Fact 1.23: Rank 22: Peter Crouch played for Aston Villa, Southampton, Liverpool, Portsmouth, Tottenham Hotspur and Stoke City, scoring 107 goals in 454 games (ratio 0.23).
  Fact 1.24: Rank 22: Paul Scholes (position MF) played for Manchester United, scoring 107 goals in 499 games (ratio 0.21).
  Fact 1.25: Rank 24: Darren Bent played for Ipswich Town, Charlton Athletic, Tottenham Hotspur, Sunderland, Aston Villa and Fulham, scoring 106 goals in 276 games (ratio 0.38).
  Fact 1.26: Rank 25: Harry Kane played for Tottenham Hotspur and Norwich City, scoring 104 goals in 149 games (ratio 0.70).
  Fact 1.27: Rank 26: Didier Drogba played for Chelsea, scoring 104 goals in 254 games (ratio 0.41).
  Fact 1.28: Rank 27: Romelu Lukaku played for West Bromwich Albion, Everton and Manchester United, scoring 101 goals in 216 games (ratio 0.47).
  Fact 1.29: Rank 28: Matt Le Tissier (position MF) played for Southampton, scoring 100 goals in 270 games (ratio 0.37).
  Fact 1.30: Italics mark players still playing professional football.
  Fact 1.31: Bold marks players still playing in the Premier League.

Retrieved items:
<item 1>
List of Premier League players with 100 or more goals
gulf Associated competitions Asia Trophy FA Community Shield FA Cup EFL Cup UEFA Champions League UEFA Europa League Premier League 2 U18 Premier League Premier
League International Cup Retrieved from `` https://en.wikipedia.org/w/index.php?title=List_of_Premier_League_players_with_100_or_more_goals&oldid=837185393 ''
Categories : Lists of Premier League players Association football records and statistics Hidden categories : Wikipedia pending changes protected pages Use dmy
dates from March 2012 Articles with hCards Talk About Wikipedia Bosanski Dansk Español Italiano Shqip Українська Edit links This page was last edited on 19
April 2018 , at 07 : 24 . About Wikipedia
</item 1>

<item 2>
Reading F.C.
Reading have lost the two highest - scoring matches in the history of the Premier League ; Portsmouth 7 -- 4 Reading on 29 September 2007 , and Tottenham
Hotspur 6 -- 4 Reading on 29 December 2007 , as well as losing the highest - scoring League Cup game , Reading 5 -- 7 Arsenal on 30 October 2012 . The player
with the most league appearances is Martin Hicks , with 500 from 1978 to 1991 . The most capped player is Kevin Doyle , who earned 26 for the Republic of
Ireland whilst at the club . The most league goals in total and in a season are held by Ronnie Blackman with 158 from 1947 to 1954 and 39 in 1951 -- 52
respectively . The player with the most league goals in a game is Arthur Bacon with six against Stoke City in 1930 -- 31 . The first Reading - based player to
play in the FIFA World Cup was Bobby Convey in 2006 with the United States .
</item 2>

<item 3>
List of owners of English football clubs
List of owners of English football clubs - wikipedia List of owners of English football clubs Jump to : navigation , search This is a list of the current owners
of English football clubs , as well as ( in some cases ) their estimated net worth and source of wealth . All figures are listed in millions rather than
billions . For example , £ 1,000 m would be one billion ( 1,000,000,000 ) pounds . Only shareholders with a significant interest ( above 10 % ) are listed .
Contents ( hide ) 1 Premier League 2 Football League Championship 3 League One 4 League Two 5 References Premier League ( edit ) This list is incomplete ; you
can help by expanding it . Club Owner ( s ) Estimated combined net worth Source of wealth Arsenal ( more information ) E. Stanley Kroenke ( 67.05 % ) Alisher
Usmanov ( 30.04 % ) 15 !
</item 3>

<item 4>
Reading hold records for the Premier League’s two highest-scoring matches (both defeats in 2007) and the League Cup’s highest-scoring game (a 7–5 loss to
Arsenal, 2012). Martin Hicks made 500 league appearances; Kevin Doyle earned 26 Ireland caps at the club. Ronnie Blackman holds league scoring records (158
total; 39 in 1951–52), while Arthur Bacon scored six in one game. Steve Death’s 1,103-minute
</item 4>

<item 5>
Reading F.C.
Brentford Bristol City Burton Albion Cardiff City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Millwall Norwich City Nottingham Forest
Preston North End Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Wolverhampton Wanderers Former clubs AFC Bournemouth Blackburn
Rovers Blackpool Brighton & Hove Albion Burnley Charlton Athletic Colchester United Coventry City Crewe Alexandra Crystal Palace Doncaster Rovers Gillingham
Huddersfield Town Leicester City Luton Town Milton Keynes Dons Newcastle United Oldham Athletic Peterborough United Plymouth Argyle Portsmouth Rotherham United
Scunthorpe United Southampton Southend United Stoke City Swansea City Swindon Town Watford West Bromwich Albion West Ham United Wigan Athletic Yeovil Town
Competition Seasons Teams ( winners ) Players ( foreign ) ( International Caps ) Managers ( current ) Stadia Referees Statistics and awards Record EFL Awards
Golden Boot Golden Glove Manager of the Month Player of the Month Hat - tricks Young Player of the Month Finances Club Owners Premier League -- Football League
gulf Sponsors Coca - Cola ( 2004 -- 10 ) Npower ( 2010 -- 13 ) Sky Bet ( 2013 -- 18 ) Associated competitions
</item 5>

<item 6>
List of Premier League players with 100 or more goals
68 6 Fowler , Robbie Robbie Fowler Liverpool , Leeds United , Manchester City 163 379 0.43 7 Defoe , Jermain Jermain Defoe West Ham United , Portsmouth ,
Tottenham Hotspur , Sunderland , Bournemouth 162 485 0.33 8 Owen , Michael Michael Owen Liverpool , Newcastle United , Manchester United , Stoke City 150 326
0.46 9 Ferdinand , Les Les Ferdinand Queens Park Rangers , Newcastle United , Tottenham Hotspur , West Ham United , Leicester City , Bolton Wanderers 149 351
0.42 10 Sheringham , Teddy Teddy Sheringham Nottingham Forest , Tottenham Hotspur , Manchester United , Portsmouth , West Ham United 146 418 0.35 11 van Persie
, Robin Robin van Persie Arsenal , Manchester United 144 280 0.51 12 Agüero , Sergio Sergio Agüero Manchester City 143 204 0.70 13 Hasselbaink , Jimmy Floyd
Jimmy Floyd Hasselbaink Leeds United , Chelsea , Middlesbrough , Charlton Athletic 127 288 0.44 14 Keane ,
</item 6>

<item 7>
List of Premier League players with 100 or more goals
Bold shows players still playing in the Premier League . See also ( edit ) English football first tier top scorers List of top Premier League goal scorers by
season List of Premier League players with 500 or more appearances References ( edit ) Jump up ^ `` Bent poised to join 100 club '' . PremierLeague.com .
Premier League . 30 January 2012 . Archived from the original on 20 October 2013 . Retrieved 2 February 2012 . Jump up ^ `` Bent delighted to join 100 goals
club '' . PremierLeague.com . Premier League . 2 February 2012 . Retrieved 2 February 2012 . Jump up ^ Dan Kilpatrick ( 4 February 2018 ) . `` Tottenham striker
Harry Kane scores 100th Premier League goal '' . ESPN . ^ Jump up to : `` Premier League Player Stats : Goals '' . PremierLeague.com . Premier League .
Retrieved 10 December 2017 . Jump up ^ `` Premier League Players -- Overview and Stats '' . PremierLeague.com . Premier League .
</item 7>

<item 8>
List of Premier League players with 100 or more goals
Newcastle United Southampton Stoke City Swansea City Tottenham Hotspur Watford West Bromwich Albion West Ham United Former Aston Villa Barnsley Birmingham City
Blackburn Rovers Blackpool Bolton Wanderers Bradford City Cardiff City Charlton Athletic Coventry City Derby County Fulham Hull City Ipswich Town Leeds United
Middlesbrough Norwich City Nottingham Forest Oldham Athletic Portsmouth Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Swindon Town
Wigan Athletic Wimbledon ( defunct ) Wolverhampton Wanderers ( returning in 2018 - 19 ) Competition Teams winners Players foreign foreign scorers winners
Managers Stadia Founding Broadcasting foundation Broadcasters Referees Statistics and awards Records All - time table Hat - tricks Highest scores Golden Boot
Golden Glove Manager of the Season Player of the Season Manager of the Month Player of the Month Goal of the Month Players with 500 + appearances Players with
100 + goals Top scorers by season Goalkeepers with 100 + clean sheets 10 Seasons Awards 20 Seasons Awards Finances Richest clubs : Deloitte list Forbes ' list
Team owners Transfer records Game 39 Premier League -- Football League gulf Associated competitions Asia Trophy FA Community Shield FA Cup EFL Cup UEFA
Champions League UEFA Europa League
</item 8>

<item 9>
List of Premier League players with 100 or more goals
PremierLeague.com . Premier League . Retrieved 10 December 2017 . Premier League Seasons 1992 -- 93 1993 -- 94 1994 -- 95 1995 -- 96 1996 -- 97 1997 -- 98 1998
-- 99 1999 -- 2000 2000 -- 01 2001 -- 02 2002 -- 03 2003 -- 04 2004 -- 05 2005 -- 06 2006 -- 07 2007 -- 08 2008 -- 09 2009 -- 10 2010 -- 11 2011 -- 12 2012 --
13 2013 -- 14 2014 -- 15 2015 -- 16 2016 -- 17 2017 -- 18 2018 -- 19 Clubs 2017 -- 18 AFC Bournemouth Arsenal Brighton & Hove Albion Burnley Chelsea Crystal
Palace Everton Huddersfield Town Leicester City Liverpool Manchester City Manchester United Newcastle United Southampton Stoke City Swansea City Tottenham
Hotspur Watford West Bromwich Albion West Ham
</item 9>

<item 10>
Manchester United F.C.
Stoke City Swansea City Tottenham Hotspur Watford West Bromwich Albion West Ham United Former Aston Villa Barnsley Birmingham City Blackburn Rovers Blackpool
Bolton Wanderers Bradford City Cardiff City Charlton Athletic Coventry City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Norwich City
Nottingham Forest Oldham Athletic Portsmouth Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Swindon Town Wigan Athletic Wimbledon (
defunct ) Wolverhampton Wanderers ( returning in 2018 - 19 ) Competition Teams winners Players foreign foreign scorers winners Managers Stadia Founding
Broadcasting foundation Broadcasters Referees Statistics and awards Records All - time table Hat - tricks Highest scores Golden Boot Golden Glove Manager of the
Season Player of the Season Manager of the Month Player of the Month Goal of the Month Players with 500 + appearances Players with 100 + goals Top scorers by
season Goalkeepers with 100 + clean sheets 10 Seasons Awards 20 Seasons Awards Finances Richest clubs : Deloitte list Forbes ' list Team owners Transfer records
Game 39 Premier League -- Football League gulf Associated competitions Asia Trophy FA Community Shield FA Cup EFL Cup UEFA Champions League UEFA Europa League
Premier League 2 U18 Premier League Premier
</item 10>

<item 11>
Manchester United F.C.
With 33 titles between them ( 20 for Manchester United , 13 for Arsenal ) this fixture has become known as one of the finest Premier League match - ups in
history . Global brand Aeroflot is an official carrier of the club . Manchester United has been described as a global brand ; a 2011 report by Brand Finance ,
valued the club 's trademarks and associated intellectual property at £ 412 million -- an increase of £ 39 million on the previous year , valuing it at £ 11
million more than the second best brand , Real Madrid -- and gave the brand a strength rating of AAA ( Extremely Strong ) . In July 2012 , Manchester United was
ranked first by Forbes magazine in its list of the ten most valuable sports team brands , valuing the Manchester United brand at $2.23 billion . The club is
ranked third in the Deloitte Football Money League ( behind Real Madrid and Barcelona ) . In January 2013 , the club became the first sports team in the world
to be valued at $3 billion . Forbes Magazine valued the club at $3.3 billion -- $1.2 billion higher than the next most valuable sports team .
</item 11>

<item 12>
List of Premier League players with 100 or more goals
During the 1995 -- 96 season , Alan Shearer became the first player to score 100 Premier League goals , and holds the record for the fewest games taken to reach
100 , doing so in 124 appearances . He also holds the record for most goals scored in the Premier League . After Shearer , Harry Kane is the second - fastest to
100 goals , doing so in 141 games . Players ( edit ) As of 18 April 2018 . Sources : List of Premier League players with 100 or more goals Rank Player Position
Premier League club ( s ) Goals Played Ratio Shearer , Alan Alan Shearer Blackburn Rovers , Newcastle United 260 441 0.59 Rooney , Wayne Wayne Rooney Everton ,
Manchester United 208 484 0.43 Cole , Andy Andy Cole Newcastle United , Manchester United , Blackburn Rovers , Fulham , Manchester City , Portsmouth 187 414
0.45 Lampard , Frank Frank Lampard MF West Ham United , Chelsea , Manchester City 177 609 0.29 Henry , Thierry Thierry Henry Arsenal 175 258 0.68 6 Fowler ,
Robbie Robbie Fowler Liverpool ,
</item 12>

<item 13>
The references document Manchester United’s attendance figures alongside those of the Premier League, Bundesliga and La Liga for 2012–13; reports on the club’s
European support, local supporters’ clubs, a claimed 333-million fanbase, Facebook popularity and crowd noise; and material on rivalries with Liverpool and
Arsenal, including Wenger–Ferguson. Sources include ESPN, The Independent, Daily Mail, BBC, The Guardian, club websites and Brand Finance (2011).
</item 13>

<item 14>
List of Premier League players with 100 or more goals
Ryan Ryan Giggs MF Manchester United 109 632 0.17 22 Crouch , Peter Peter Crouch Aston Villa , Southampton , Liverpool , Portsmouth , Tottenham Hotspur , Stoke
City 107 454 0.23 22 Scholes , Paul Paul Scholes MF Manchester United 107 499 0.21 24 Bent , Darren Darren Bent Ipswich Town , Charlton Athletic , Tottenham
Hotspur , Sunderland , Aston Villa , Fulham 106 276 0.38 25 Kane , Harry Harry Kane Tottenham Hotspur , Norwich City 104 149 0.70 26 Drogba , Didier Didier
Drogba Chelsea 104 254 0.41 27 Lukaku , Romelu Romelu Lukaku West Bromwich Albion , Everton , Manchester United 101 216 0.47 28 Le Tissier , Matt Matt Le
Tissier MF Southampton 100 270 0.37 Italics show players still playing professional football ; Bold shows players still playing in the Premier League .
</item 14>

<item 15>
As of April 2018, 28 players had scored at least 100 Premier League goals. Alan Shearer led with 260, reached 100 fastest (124 games), and was the only player
to score 100 for two clubs. Wayne Rooney ranked second (208); Harry Kane was second-fastest to 100 (141 games). Sergio Agüero had the best scoring rate among
listed players (0.70 goals per game). Other distinctions: Frank Lampard was the highest-scoring
</item 15>

<item 16>
Manchester United F.C.
2009 and 2011 Manchester United are one of the most successful clubs in Europe . The club 's first trophy was the Manchester Cup , which it won as Newton Heath
LYR in 1886 . In 1908 , the club won its first league title , and won the FA Cup for the first time the following year . Manchester United won the most trophies
in the 1990s ; five league titles , four FA Cups , one League Cup , five Charity Shields ( one shared ) , one UEFA Champions League , one UEFA Cup Winners ' Cup
, one UEFA Super Cup and one Intercontinental Cup . The club holds the record for most top - division titles ( 20 ) -- including a record 13 Premier League
titles -- and FA Community Shields ( 21 ) . It was also the first English club to win the European Cup in 1968 , and , as of 2017 , is the only British club to
have won the Club World Cup , in 2008 . United also became the sole British club to win the Intercontinental Cup , in 1999 .
</item 16>

<item 17>
List of Premier League players with 100 or more goals
List of Premier League players with 100 or more goals - wikipedia List of Premier League players with 100 or more goals This is the latest accepted revision ,
reviewed on 19 April 2018 . Jump to : navigation , search See also : List of footballers in England and Scotland by number of league goals Alan Shearer was the
first player to score 200 Premier League goals , and only player to score 100 goals for two clubs . Wayne Rooney is the second Premier League player to score
200 goals or more , behind only Shearer and the only active player as of 2018 to do so . Frank Lampard is the Premier League 's highest scoring midfielder of
all time . Thierry Henry scored 175 Premier League goals , the most by a foreign player . Ryan Giggs is the only player to have scored in each of the first 21
Premier League seasons . Didier Drogba is the only African player to score 100 Premier League goals . Since the Premier League 's formation at the start of the
1992 -- 93 season , 28 players have managed to accrue 100 or more goals in the competition .
</item 17>

<item 18>
A 2017 Wikipedia list of significant shareholders (over 10%) in English football clubs across the Premier League and Football League divisions, with estimated
combined wealth and sources where available. Examples include Kroenke and Usmanov at Arsenal, Abramovich at Chelsea, the Glazers at Manchester United, and
supporter trusts at some lower-league clubs. The list is explicitly incomplete, and figures and ownership details reflect the page’s 2017 snapshot.
</item 18>

<item 19>
Reading F.C.
-- 09 2009 -- 10 2010 -- 11 2011 -- 12 2012 -- 13 2013 -- 14 2014 -- 15 2015 -- 16 2016 -- 17 2017 -- 18 Clubs 2017 -- 18 AFC Bournemouth Arsenal Brighton &
Hove Albion Burnley Chelsea Crystal Palace Everton Huddersfield Town Leicester City Liverpool Manchester City Manchester United Newcastle United Southampton
Stoke City Swansea City Tottenham Hotspur Watford West Bromwich Albion West Ham United Former Aston Villa Barnsley Birmingham City Blackburn Rovers Blackpool
Bolton Wanderers Bradford City Cardiff City Charlton Athletic Coventry City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Norwich City
Nottingham Forest Oldham Athletic Portsmouth Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Swindon Town Wigan Athletic Wimbledon
Wolverhampton Wanderers Competition Teams winners Players foreign foreign scorers winners Managers current Stadia Founding Broadcasting foundation Broadcasters
Referees Statistics and awards Records All - time table Hat - tricks Highest scores Golden Boot Golden Glove Manager of the Season Player of the Season Manager
of the Month Player of the Month Goal of the Month Players with 500 + appearances
</item 19>

<item 20>
List of Premier League players with 100 or more goals
Charlton Athletic 127 288 0.44 14 Keane , Robbie Robbie Keane Coventry City , Leeds United , Tottenham Hotspur , Liverpool , West Ham United , Aston Villa 126
349 0.36 15 Anelka , Nicolas Nicolas Anelka Arsenal , Liverpool , Manchester City , Bolton Wanderers , Chelsea , West Bromwich Albion 125 364 0.34 16 Yorke ,
Dwight Dwight Yorke Aston Villa , Manchester United , Blackburn Rovers , Birmingham City , Sunderland 123 375 0.33 17 Gerrard , Steven Steven Gerrard MF
Liverpool 120 504 0.24 18 Wright , Ian Ian Wright Arsenal , West Ham United 113 213 0.53 19 Dublin , Dion Dion Dublin Manchester United , Coventry City , Aston
Villa 111 312 0.36 20 Heskey , Emile Emile Heskey Leicester City , Liverpool , Birmingham City , Wigan Athletic , Aston Villa 110 516 0.21 21 Giggs , Ryan Ryan
Giggs MF Manchester United 109 632 0.17 22 Crouch ,
</item 20>
=== END ITEM id=be040457b845806d ===

=== ITEM id=cc524285de88dc5e ===
Gold sentences and facts:
Sentence 0: Jack and Jill is an American bimonthly magazine for children 7 to 12 years old that takes its title from the nursery rhyme of the same name.
  Fact 0.0: Jack and Jill is an American magazine for children.
  Fact 0.1: Jack and Jill is published bimonthly.
  Fact 0.2: Jack and Jill is for children 7 to 12 years old.
  Fact 0.3: The title of Jack and Jill comes from the nursery rhyme of the same name.
Sentence 1: Paper, stylized as PAPER, is a New York City-based independent magazine focusing on fashion, popular culture, nightlife, music, art and film.
  Fact 1.0: Paper, stylized as PAPER, is a New York City-based magazine.
  Fact 1.1: Paper is an independent magazine.
  Fact 1.2: Paper focuses on fashion.
  Fact 1.3: Paper focuses on popular culture.
  Fact 1.4: Paper focuses on nightlife.
  Fact 1.5: Paper focuses on music.
  Fact 1.6: Paper focuses on art.
  Fact 1.7: Paper focuses on film.

Retrieved items:
<item 1>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 1>

<item 2>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 2>

<item 3>
Mighty Jill Off
Mighty Jill Off is a 2D platform independently developed freeware video game designed by Anna Anthropy, with art by James Harvey and music by Andrew Toups.

 It stars a submissive named Jill, who has a boot fetish and is forced to climb up a tower after her Queen kicks her down it as punishment.

 Jill does this by jumping and slowly descending over obstacles.

 Jill can be defeated in one hit by these obstacles, but will return to the last check point.

 The game serves as an homage to the 1986 arcade game "Mighty Bomb Jack".

 It had follow-ups, such as "Mighty Jill Off - Jill Off Harder Edition" and "Jill Off With One Hand".

 Jill made a cameo appearance in the 2010 video game "Super Meat Boy" as a playable character.
</item 3>

<item 4>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 4>

<item 5>
Windows: The Official Magazine
Windows: The Official Magazine is a technology magazine produced by Future plc in association with Microsoft, and published worldwide.

 The title describes itself as "A PC magazine for real life", and contains news, features, guides and reviews designed to show readers how to make better use of
their Windows PC.
</item 5>

<item 6>
Football World
Football World, later renamed "Athletic World", was an American magazine devoted to the coverage of inter-collegiate sports.

 Its masthead described it as "A Magazine With a Mission to Serve the College Man," a publication "devoted to Inter-collegiate Athletics and sports of Amateur
standing only."

 It was founded in 1921 by J. D. Fetzer.

 The name of the magazine was later changed to "Athletic World" as the coverage extended to a broader range of sports, including women's swimming.

 Unlike other sports magazines of the era, which focused on promoting a healthy lifestyle, "Football World/Athletic World" celebrated the entertainment value of
sports with a special emphasis on the personalities of famous athletes.

 The magazine was renamed "Outing" in December 1924, reflecting a change in its focus.
</item 6>

<item 7>
Computer Magazine
"Computer Magazine" is a free publication (in addition to their webcasts and other resources) sponsored by the nonprofit UTCP (United Technology and Computing
Professionals) organization, and as such charges no fees for the publication nor is influenced by advertising, so their reviews are relied on in the industry
and considered unbiased and thorough.

 "Computer Magazine" is one of the early large technology publications and resources available on the web still existent and thriving today and that has
remained independent.

 ComputerMagazine.com is a tech news and resources consolidator that publishes part of the site in a semi-time line/blogging format that is popular among their
wide following of subscriber and non-subscriber readers, allowing readers to respond and comment on various articles.

 Site contributors include many of the well known technology authors, experts and publication sources, content and articles are provided by major technology
syndicators and by external expert technology sources (such as "Computer World", "Information Week", "Network World", "Wired," "Time", etc.)
</item 7>

<item 8>
Jack &amp; Diane (film)
Jack & Diane is a 2012 American romantic horror film written and directed by Bradley Rust Gray, and starring Riley Keough and Juno Temple.

 Olivia Thirlby and Ellen Page were originally cast for the lead roles in 2008 before the project was postponed.
</item 8>

<item 9>
Guitar World
Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.

 It contains original interviews, album and gear reviews, and guitar and bass tablature of approximately five songs each month.

 The magazine is published 13 times per year (12 monthly issues and a holiday issue).

 Formerly owned by Harris Publications, Future US bought the magazine in 2003.

 In 2012, NewBay Media bought the Music division of Future US.

 The latter company also published a spin-off title, Guitar Legends, each issue of which typically combined past articles from "Guitar World" under a specific
theme.
</item 9>

<item 10>
Shape (magazine)
Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight
fitness) and became the number one women's fitness magazine.

 At that time, Weider Enterprises consisted primarily of the bodybuilding magazine "Muscle & Fitness".

 Joe Weider and Christine MacIntyre had differing views of how to present "Shape", Weider endorsing a less journalistic and more commercial approach to
articles, MacIntyre endorsing a more academic, doctor-based magazine.

 Weider also endorsed a sexier approach to editorial while MacIntyre endorsed a healthier look for women, eschewing sexiness in the models and the copy.

 MacIntyre largely won that battle, editing a magazine that required that every byline have an advanced medical degree, that cover models should look healthy
rather than sexy, and that sexist language be avoided.

 Christine MacIntyre was the editor-in-chief until her death in 1988.

 Tara Kraft is the current editor-in-chief.

 "Shape" found a readership based on that formula.
</item 10>

<item 11>
Jack and Jill (magazine)
Jack and Jill is an American bimonthly magazine for children 7 to 12 years old that takes its title from the nursery rhyme of the same name.

 It features stories and educational activities.
</item 11>

<item 12>
Paper (magazine)
Paper, stylized as PAPER, is a New York City-based independent magazine focusing on fashion, popular culture, nightlife, music, art and film.

 Past cover models include Kim Kardashian, Demi Lovato, Katy Perry, Miley Cyrus, Prince, CL, and Jennifer Lopez.
</item 12>

<item 13>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 13>

<item 14>
Jack Johnson (album)
Jack Johnson, later reissued as A Tribute to Jack Johnson, is a 1971 studio album and soundtrack by American jazz trumpeter, composer, and bandleader Miles
Davis.

 In 1970, Davis was asked by Bill Cayton to record music for his documentary of the same name on the life of boxer Jack Johnson.

 Johnson's saga resonated personally with Davis, who wrote in the album's liner notes of Johnson's mastery as a boxer, his affinity for fast cars, jazz,
clothes, and beautiful women, his unreconstructed blackness, and his threatening image to white men.

 This was the second film score he had composed, after "Ascenseur pour l'échafaud" in 1957.
</item 14>

<item 15>
Essence (magazine)
Essence is a monthly magazine for African American women between the ages of 18 and 49.

 It is the only magazine that focuses on reaching an audience of black women, revolves around the black woman experience, and has remained for a long period of
time.

 The magazine covers fashion, lifestyle and beauty, with an intimate girlfriend-to-girlfriend tone, and its slogan "Fierce, Fun, and Fabulous" suggests the
magazine's goal of empowering African-American women.

 The topics the magazine discusses range from celebrities, to fashion, to point-of-view pieces addressing current issues in the African-American community.

 A number of its readers engage closely and personally with the publication, and it claims to be the magazine "for and about Black women".
</item 15>

<item 16>
Girls' Life (magazine)
Girls' Life is an American teen magazine.

 It was launched in 1994 by Monarch Services.

 The magazine is headquartered in Baltimore, Maryland.
</item 16>

<item 17>
Diva (magazine)
DIVA is a leading lesbian magazine in the United Kingdom, published monthly.

 It was launched in March 1994 by Millivres Ltd, under the editorship of Frances Williams and is now published by Twin Media Group, which is owned by Silke
Bader and Linda Riley.

 Silke Bader is also the publisher of Curve magazine in the USA and LOTL in Australia, and Linda Riley runs the European Diversity Awards and is the former
publisher of g3 magazine in the UK.
</item 17>

<item 18>
Girlfriends (magazine)
Girlfriends was a women's magazine that provided critical coverage of culture, entertainment and world events from a lesbian perspective.

 It was founded by Jacob Anderson-Minshall, Diane Anderson-Minshall and Heather Findlay.

 It also offered relationship, health and travel advice.

 Published monthly from San Francisco since 1993, it was distributed nationwide by Disticor.

 It had the same publisher as lesbian erotica magazine "On Our Backs", but distanced itself from its pornographic counterpart by refusing to carry sexual ads.

 "Girlfriends" magazine ceased publication in 2006.
</item 18>

<item 19>
Ranger Rick
Ranger Rick, originally Ranger Rick's Nature Magazine, is a children’s nature magazine that is published by the United States National Wildlife Federation.

 The magazine offers feature articles and activities for children, ages 7 and up, in order to spark their interest in the outdoors and become more actively
involved in the environment.

 The magazine's primary intention is to instill a passion for nature and promote activity outdoors.

 NWF also publishes two companion magazines, "Ranger Rick Jr.", which is aimed at ages 4–7, and "Ranger Rick Cub", which is aimed at kids 0–4 years old.)
</item 19>

<item 20>
Computer Magazine
Computer Magazine (and their website www.ComputerMagazine.com) is a popular magazine and online news site on computing and technology, offering current news and
reviews of popular and new business and consumer technologies, software, hardware, mobile computing, tablets, PCs, Macs, Windows, Linux, telecom, cellular,
wireless, data, cloud and science news on digital technologies and everything in the "tech-sphere and digi-verse", especially focused on information technology,
devices, software and services and related subjects, such as networking, servers, data centers and corporate data infrastructure technologies, and the Internet.

 Their online site, since 1997, is located at ComputerMagazine.com.

 "Computer Magazine" produces industry instructional and a popular ongoing webcast/podcast talk show and performs evaluations and reviews of IT industry
technology products, hardware, software and services with objective reporting widely respected as independent and objective, and trusted in the industry.
</item 20>
=== END ITEM id=cc524285de88dc5e ===

=== ITEM id=95005aabd9c8e010 ===
Gold sentences and facts:
Sentence 0: People 's Postcode Lottery has a number of celebrity `` ambassadors '' . In March 2018 , these included David Attenborough , Clare Balding , Brian Blessed , Judi Dench , Shobna Gulati , Tim Healy , Stephen Jardine , Ellen MacArthur , Aggie MacKenzie , Carey Mulligan , John Stapleton and Emma Thompson . Fiona Phillips became an ambassador for People 's Postcode Lottery at the end of 2012 , leading the organisation 's DRTV campaigns .
  Fact 0.0: People's Postcode Lottery has a number of celebrity 'ambassadors'.
  Fact 0.1: In March 2018, the celebrity ambassadors of People's Postcode Lottery included David Attenborough.
  Fact 0.2: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Clare Balding.
  Fact 0.3: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Brian Blessed.
  Fact 0.4: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Judi Dench.
  Fact 0.5: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Shobna Gulati.
  Fact 0.6: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Tim Healy.
  Fact 0.7: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Stephen Jardine.
  Fact 0.8: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Ellen MacArthur.
  Fact 0.9: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Aggie MacKenzie.
  Fact 0.10: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Carey Mulligan.
  Fact 0.11: In March 2018, the celebrity ambassadors of People's Postcode Lottery included John Stapleton.
  Fact 0.12: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Emma Thompson.
  Fact 0.13: Fiona Phillips became an ambassador for People's Postcode Lottery at the end of 2012.
  Fact 0.14: Fiona Phillips was leading People's Postcode Lottery's DRTV campaigns.

Retrieved items:
<item 1>
Lynne Hobbs
Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe Wicks Kevin Wicks Lorraine Wicks Simon Wicks Debbie Wilkins Cindy Williams
James Willmott - Brown Willy May Wright Lists of characters By year : 1985 1986 2017 2018 Others : Flaherty family Dickens Hill inmates The Banned band members
Characters from spin - offs Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lynne_Hobbs&oldid=838104750 '' Categories : EastEnders characters
Fictional characters introduced in 2000 Female characters in television Hidden categories : Articles needing additional references from March 2011 All articles
needing additional references All articles with unsourced statements Articles with unsourced statements from January 2011 Use dmy dates from March 2011 Talk
Contents About Wikipedia Gaeilge Edit links This page was last edited on 24 April 2018 , at 23 : 33 . About Wikipedia
</item 1>

<item 2>
List of owners of English football clubs
$26 M JobServe Coventry City Joy Seppala & Dermot Coleman Sisu Capital Crawley Town The Executors of Bruce Winfield 's Estate Freight transport and inheritance
from marketing services Crewe Alexandra N. Hassall ( 32 % of 60 % holding company ) D. Potts ( 23 % of 60 % holding company ) RJ Rowlinson ( 25 % ) The
Rowlinson Group Exeter City Exeter City FC Supporters ' Trust - Trust Ownership Working Group Supporters Trust Grimsby Town John Fenty ( 42.91 % ) Mike Parker (
22 % ) The Mariners Trust ( 14.13 % ) $18 M Five Star Fish Entrepreneur Supporters Trust Luton Town Luton Town Football Club 2020 LTD Mansfield Town John
Radford Morecambe Peter McGuigan Newport County Newport County AFC Supporters Trust Supporters Trust Notts County Alan Hardy ( 1 ) Paragon ) , private companies
Port Vale Norman Smurthwaite ( 100 % ) $39 M Property Stevenage Phil Wallace ( 91 % ) 05 !
</item 2>

<item 3>
Draft lottery (1969)
Contents ( hide ) 1 Method 2 Origins and consequences 3 Modification 4 Present Day Use 5 References 6 External links Method ( edit ) The days of the year (
including February 29 ) were written on slips of paper . These pieces of paper were then placed in separate plastic capsules that were mixed in a shoebox and
then dumped into a deep glass jar . Capsules were drawn from the jar one at a time . The first number drawn was 258 ( September 14 ) , so all registrants with
that birthday were assigned lottery number 1 . The second number drawn corresponded to April 24 , and so forth . All men of draft age ( born 1944 to 1950 ) who
shared a birth date would be called to serve at once . The first 195 birthdates drawn were later called to serve in the order they were drawn ; the last of
these was September 24 . Also on December 1 , 1969 , a second lottery was held with the 26 letters of the alphabet .
</item 3>

<item 4>
Dancing on Ice
Torvil and Dean themselves then made a special in - studio appearance towards the end , thanking the contestants , hosts and judges , and of course , the home
viewers for their votes . Series overview Nine series have been broadcast , as summarised below . Series Start Finish Couples Weeks Winning celebrity Winning
professional Presenters Ice panel Guest judges 14 January 2006 4 March 2006 10 8 Gaynor Faye Daniel Whiston Phillip Schofield Holly Willoughby Robin Cousins
Karen Barber Nicky Slater Jason Gardiner Karen Kresge N / A 20 January 2007 17 March 2007 11 9 Kyran Bracken Melanie Lambert Robin Cousins Karen Barber Nicky
Slater Jason Gardiner Natalia Bestemianova 13 January 2008 16 March 2008 13 10 Suzanne Shaw Matt Evers Robin Cousins Karen Barber Nicky Slater Jason Gardiner
Ruthie Henshall 11 January 2009 22 March 2009 11 Ray Quinn Maria Filippov 5 10 January 2010 28 March 2010 14 12 Hayley Tamaddon Daniel Whiston Robin Cousins
Karen Barber Nicky Slater Jason Gardiner Emma Bunton Michael Ball ( week
</item 4>

<item 5>
Lynne Hobbs
Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie McFarlane Poppy Meadow Darren Miller Demi Miller Keith Miller Mickey Miller Rosie Miller Rob Minter
Archie Mitchell Ben Mitchell Danny Mitchell Glenda Mitchell Grant Mitchell Jamie Mitchell Kate Mitchell Little Mo Mitchell Peggy Mitchell Ronnie Mitchell Roxy
Mitchell Sam Mitchell Tiffany Mitchell Vinnie Monks Alfie Moon Anthony Moon Danny Moon Eddie Moon Jake Moon Michael Moon Nana Moon Spencer Moon Tyler Moon
Trevor Morgan Rod Norman Andy O'Brien Mercy Olubunmi Ali Osman Mehmet Osman Sue Osman Steve Owen Annie Palmer George Palmer Lola Pearce Minty Peterson Frankie
Pierre Paul Priestly Irene Raymond Louise Raymond Simon Raymond Terry Raymond Dennis Rickman Binnie Roberts Roly Willy Roper Matthew Rose Colin Russell Mandy
Salter Trevor Short Lydia Simmonds Ethel Skinner Charlie Slater Sean Slater Zoe Slater Leon Small Babe Smith Gus Smith Mary Smith Dan Sullivan Gavin Sullivan
Dawn Swann Celestine and Etta Tavernier Clyde Tavernier Hattie Tavernier Jules Tavernier Kelly Taylor Heather Trott Anthony Trueman Paul Trueman Yolande Trueman
Owen Turner Angie Watts Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe
</item 5>

<item 6>
Dancing on Ice
Design Award Best Costume Design Nominated 2011 National Television Awards Most Popular Talent Show Nominated RTS Craft & Design Award Best Costume Design
Nominated 2012 National Television Awards Most Popular Talent Show Nominated 2013 National Television Awards Most Popular Talent Show Nominated 2014 National
Television Awards Most Popular Talent Show Nominated TRIC Awards TRIC Special Award Won Guest singers Series 2 -- Week 6 : Take That with `` Shine '' and ``
Patience '' Series 3 -- Week 3 : Westlife with `` World of Our Own '' and `` Us Against The World '' Series 3 -- Week 9 : Leona Lewis with `` Footprints in the
Sand '' and `` Better in Time '' Series 4 -- Week 5 : Bette Midler with `` From a Distance '' Series 4 -- Week 7 : Will Young with `` Let It Go '' Series 4 --
Week 10 : Girls Aloud with `` Untouchable '' Series 5 -- Week 2 : The Saturdays with `` Ego '' Series 5 -- Week 5 : Mumford & Sons with `` The Cave '' Series 5
-- Week 5 : Pixie Lott with `` Use Somebody '' and `` Cry Me Out '' Series
</item 6>

<item 7>
People's Postcode Lottery
Postcode Challenge ( edit ) From 2008 to 2010 , People 's Postcode Lottery sponsored Postcode Challenge , a quiz show hosted by Angus Purden on STV .
Sponsorship ( edit ) Novamedia has worked with a number of leading TV production companies and public and commercial broadcasters to support the promotion of
its lotteries . Novamedia inspired and paid Endemol to produce TV game shows such as Deal or No Deal and 1 vs 100 .
</item 7>

<item 8>
Lynne Hobbs
Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986 ) Dotty Cotton Nick Cotton Stella Crawford Beppe di Marco
Bruno and Luisa di Marco Gianni di Marco Rosa di Marco Ray Dixon Jase Dyer Huw Edwards Steve Elliot Nellie Ellis Barry Evans Natalie Evans Roy Evans Fatboy
Ferreira family Conor Flaherty Mary Flaherty Fred Fonseca Arthur Fowler Lisa Fowler Mark Fowler Michelle Fowler Pauline Fowler Ruth Fowler Vicki Fowler Chelsea
Fox Libby Fox Joanne Francis Jodie Gold Vanessa Gold Marge Green Nina Harris Dexter Hartman Julie Haye Alex Healy Christine Hewitt Ted Hills Tony Hills Garry
Hobbs Lynne Hobbs Lofty Holloway Vincent Hubbard Andy Hunter Alan Jackson Bianca Jackson Billie Jackson Blossom Jackson Carmel Jackson Carol Jackson Naima
Jeffery Saeed Jeffery Al Jenkins Greg Jessop Lucas Johnson Danielle Jones Naomi Julien Gita Kapoor Sanjay Kapoor Karim family Yusef Khan Tony King Harold Legg
Donna Ludlow Joe Macer Ryan Malloy Jill Marsden Afia Masood Amira Masood Shabnam Masood Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie
</item 8>

<item 9>
Balamory
Groovy Solutions ( Series 3 -- 4 ) Josie Jump Buki Akib ( series 1 - 2 ) Kasia Haddad ( Series 3 -- 4 ) Fitness instructor Yellow house Josie Jump is My Name (
Jump a Little Higher ) ( Series 1 - 4 ) Cheer You Up ( Series 3 -- 4 ) Edie McCredie Juliet Cadzow Bus driver Blue garage / house When I Honk My Horn ( Series 1
- 4 ) Let Me Take You on a Journey ( Series 3 -- 4 ) PC Plum Andrew Agnew Policeman Black and white police station I 'm PC Plum ( Series 1 -- 4 ) Follow the
Clue ( Series 3 -- 4 ) Spencer the Painter Rodd Christensen Painter / Musician Orange house Climbing Up My Musical Ladder ( Series 1 -- 4 ) If You Need a Little
Rhythm ( Series 3 -- 4 ) Suzie Sweet Mary Riggans Shop and café workers Red shop I 'm Suzie Sweet ,
</item 9>

<item 10>
People's Postcode Lottery
People 's Postcode Lottery - wikipedia People 's Postcode Lottery Jump to : navigation , search This article does not cite any sources . Please help improve
this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( November 2017 ) ( Learn how and when to remove this
template message ) This article contains content that is written like an advertisement . Please help improve it by removing promotional content and
inappropriate external links , and by adding encyclopedic content written from a neutral point of view . ( January 2017 ) ( Learn how and when to remove this
template message ) People 's Postcode Lottery is a subscription lottery in Great Britain , run by Postcode Lottery Limited ( Gambling Commission licence numbers
000 - 000829 - N - 102511 and 000 - 000829 - R - 10251 ) .
</item 10>

<item 11>
People's Postcode Lottery
Beneficiaries ( edit ) A minimum of 32 % goes to various trusts , which in turn provide funding to charities and community projects across Great Britain and
internationally . As an external lottery manager , People 's Postcode Lottery manages several society lotteries promoted by different charities . Over 4,000
causes have received support . Ambassadors ( edit ) People 's Postcode Lottery has a number of celebrity `` ambassadors '' . In March 2018 , these included
David Attenborough , Clare Balding , Brian Blessed , Judi Dench , Shobna Gulati , Tim Healy , Stephen Jardine , Ellen MacArthur , Aggie MacKenzie , Carey
Mulligan , John Stapleton and Emma Thompson . Fiona Phillips became an ambassador for People 's Postcode Lottery at the end of 2012 , leading the organisation
's DRTV campaigns . Presenters Judie McCourt , Danyl Johnson , Jeff Brazier and Matt Johnson visit People 's Postcode Lottery winners to present them with their
cheques , attend Postcode Million events and take part in People 's Postcode Lottery advertising campaigns .
</item 11>

<item 12>
Draft lottery (1969)
Among men with the same birthdate , the order of induction was determined by the ranks of the first letters of their last , first , and middle names . Anyone
with initials `` JJJ '' would have been first within the shared birthdate , followed by `` JGJ '' , `` JDJ '' , and `` JXJ '' ; anyone with initials `` VVV ''
would have been last . SSS Draft scatterplot of the days of the year ( horizontal ) and their lottery numbers ( vertical ) . December birthdays ( far right )
were assigned many low numbers ( bottom ) , representing early induction , and few high numbers ( top ) . People soon noticed that the lottery numbers were not
distributed uniformly over the year . In particular , November and December births , or dates 306 to 366 , were assigned mainly to lower draft numbers
representing earlier calls to serve ( see figure ) . This led to complaints that the lottery was not random as the legislation required . Analysis of the
procedure suggested that mixing 366 capsules in the shoe box did not mix them sufficiently before dumping them into the jar .
</item 12>

<item 13>
People's Postcode Lottery
In 2017 Novamedia BV threatened to sue the Free Postcode Lottery ( an alternative free service which raises money through advertising and offers daily prizes to
registered users ) on the basis that they were `` passing themselves off '' as the People 's Postcode Lottery . This claim was made in spite of the fact that
the free Postcode lottery was completely free while the Peoples Postcode lottery is a paid for subscription service . Process ( edit ) People 's Postcode
Lottery is a subscription lottery . Players sign up to pay monthly in advance by direct debit or debit card . There are ten draws each month with prizes every
day . A player 's tickets are based on their playing postcode , which is most commonly their home postcode . A given postcode in Britain will usually represent
a group of houses . If more than one resident has tickets in a winning postcode , all playing neighbours collect prizes . In accordance with restrictions under
the Gambling Act 2005 , the maximum amount which can be won by a single ticket is £ 400,000 or 10 % of the total draw proceeds .
</item 13>

<item 14>
Celebrity Big Brother (U.S. TV series)
Name Age Notoriety Residence Ariadna Gutiérrez 24 Miss Colombia 2014 , runner - up in Miss Universe 2015 Miami , Florida Brandi Glanville 45 Former The Real
Housewives of Beverly Hills star Los Angeles , California Chuck Liddell 48 Mixed martial artist , UFC Hall of Famer Calabasas , California James Maslow 27 Big
Time Rush singer and actor Venice , California Keshia Knight Pulliam 38 Former The Cosby Show actress Atlanta , Georgia Marissa Jaret Winokur 45 Broadway
actress Toluca Lake , California Mark McGrath 49 Singer and television host Studio City , California Metta World Peace 38 Former NBA player Los Angeles ,
California Omarosa Manigault 44 Reality television star and former White House political aide Jacksonville , Florida Ross Mathews 38 Television host Palm
Springs , California Shannon Elizabeth 44 Actress Cape Town , South Africa Jump up ^ Brandi Glanville previously participated on the twentieth season of
Celebrity Big Brother in the United Kingdom , where she finished in 11th place . Episodes No . overall No.
</item 14>

<item 15>
People's Postcode Lottery
Contents ( hide ) 1 History 2 Process 3 Beneficiaries 4 Ambassadors 5 Postcode Challenge 6 Sponsorship 7 References 8 External links History ( edit ) The
Postcode Lottery format was introduced by the Dutch company Novamedia BV , which launched its first postcode lottery in the Netherlands in 1989 . Novamedia now
runs six lotteries using cause marketing : Nationale Postcode Loterij , Vrienden Loterij and BankGiro Loterij in the Netherlands , Svenska Postkod Lotteriet in
Sweden , People 's Postcode Lottery in Great Britain and , since July 2016 , Deutsche Postcode Lotterie in Germany . Together , they claim to have contributed
over € 7.9 billion to charitable organisations around the world . People 's Postcode Lottery was launched in the north of England in 2005 as a pilot scheme .
After a successful launch , it expanded into Scotland in 2007 and Wales in July 2010 . The lottery uses cause marketing , claiming to have been established to
raise money for charity and to increase awareness of the work of the various charities and causes supported by its players .
</item 15>

<item 16>
Dancing on Ice
Jorgie Porter Stephanie Waring Brandee Malto N / A Antony Cotton Sergey Malyshev Tamara Beckwith N / A Aggie MacKenzie N / A Molly Moenkhoff N / A Bobby Davro N
/ A Alex Murphy N / A Kem Cetinay Darya Nucci N / A Jeremy Edwards N / A Pam O'Connor David Seaman Neil Fox N / A Vicky Ogden N / A Andy Whyment Joe Pasquale
Sam Attwater N / A Fred Palascak N / A Kay Burley Sarah Greene Melinda Messenger Emily Atack N / A Zaraah Abrahams Natalia Pestova N / A Phil Gayle N / A
Frankie Poultney N / A Lee Sharpe Chris Fountain Ellery Hanley Danny Young Comedy Dave Mark Rhodes N / A David Seaman N / A Colin Ratushniak N / A Laura
Hamilton N / A Sean Rice N / A Angela Rippon Chemmy Alcott N / A Łukasz Różycki N / A Elen Rivas Laila Morse N / A Beth Tweddle N / A Todd Sand Kelly Holmes N /
A Alexandra Schauman N / A Dr.
</item 16>

<item 17>
List of owners of English football clubs
$36 M MYA Cosmetic Surgery Construction Keepmoat Fleetwood Town Andy Pilley ( 98 % ) BES Group Gillingham Paul Scally Milton Keynes Dons Pete Winkelman InterMK
Group Northampton Town David Anthony Cardoza Anthony Michael Cardoza Deborah Jones Trustees of Stuart Wilson Oldham Athletic Simon Corney ( 97 % ) Oxford United
Ian Lenagan Peterborough United Darragh MacAnthony Property Investment Rochdale Chris Dunphy Plymouth Argyle James Brent Portsmouth Michael Eisner $1 B Media ;
former CEO of The Walt Disney Company ; Tornante Rotherham United Tony Stewart 49 % J Stewart 46 % R Stewart 5 % $180 M Lighting industry Scunthorpe United
Peter Swann and family $445 M Retail ; live entertainments ; horse racing Shrewsbury Town Roland Wycherley Southend United Ron Martin Property Walsall Jeff
Bonser Wigan Athletic Dave Whelan 17 !
</item 17>

<item 18>
People's Postcode Lottery
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 18>

<item 19>
List of owners of English football clubs
$250 M DW Sports Fitness , JJB Sports League Two ( edit ) Club Owner ( s ) Estimated combined net worth Source of wealth Accrington Stanley The Styring Family (
12 % ) Accrington Stanley Supporters Fund ( 12 % ) Peter Marsden ( 10 % ) Investment trust Barnet Blackpool Owen Oyston ( 80 % ) Valeri Belokon ( 25 % ) 07 !
$105 M $195 M Publishing , Media & Estate Agency Finance , Media , Food Industry & Mining Cambridge United Grosvenor Fund Management Grosvenor Group Owned by
the Duke of Westminster and family Property Carlisle United ( more information ) A. Jenkins ( 37 % of 93 % holding company ) J. Nixon ( 18 % ) S. Pattison ( 18
% ) The United Trust ( 25.4 % ) Pioneer Foods Businessman ( retired ) Carlisle Glass Investment Trust Cheltenham Town Paul Baker Chesterfield Dave Allen
Colchester United Robbie Cowling 09 !
</item 19>

<item 20>
People's Postcode Lottery
References ( edit ) Jump up ^ Gambling Commission Account details Jump up ^ Novamedia Website , About Charity Lotteries section Jump up ^ People 's Postcode
Lottery - Charities webpage Jump up ^ People 's Postcode Lottery - Ambassadors webpage External links ( edit ) Official website Retrieved from ``
https://en.wikipedia.org/w/index.php?title=People%27s_Postcode_Lottery&oldid=836422769 '' Categories : Lotteries in the United Kingdom 2005 establishments in
the United Kingdom Hidden categories : All articles with unsourced statements Articles with unsourced statements from March 2018 Articles lacking sources from
November 2017 All articles lacking sources Articles with a promotional tone from January 2017 All articles with a promotional tone Use dmy dates from September
2014 Use British English from September 2014 Articles with unsourced statements from October 2012 Talk Contents About Wikipedia Add links This page was last
edited on 14 April 2018 , at 18 : 44 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using
this site , you agree to the Terms of Use and Privacy Policy .
</item 20>
=== END ITEM id=95005aabd9c8e010 ===

=== ITEM id=6dedb42b72663bbf ===
Gold sentences and facts:
Sentence 0:  It is an annual event hosted by the Department of Urology at the University of Virginia, and the Charlottesville Track Club.
  Fact 0.0: The event is an annual event.
  Fact 0.1: The event is hosted by the Department of Urology at the University of Virginia.
  Fact 0.2: The event is hosted by the Charlottesville Track Club.
Sentence 1: Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.
  Fact 1.0: Panera Bread Company is an American chain.
  Fact 1.1: Panera Bread Company operates bakery-café fast casual restaurants.
  Fact 1.2: Panera Bread Company's restaurants are in the United States.
  Fact 1.3: Panera Bread Company's restaurants are in Canada.

Retrieved items:
<item 1>
The European 10,000m Cup, organized annually by European Athletics since 1997, grew from the Iberian championships and was renamed in 2005. Track 10,000m races
cover 25 laps; the 1500m is a major Olympic middle-distance event. Charlottesville’s annual Bill Steers Men’s 4-Miler, held since 2004, promotes men’s health.
European under-20 championships evolved from junior games (1964, 1968)
</item 1>

<item 2>
William D. Steers
Dr. William D. Steers, August 19, 1955 – April 10, 2015, was a Paul Mellon professor and Chair of the Department of Urology at the School of Medicine of the
University of Virginia.

 Dr. Steers is past President of the American Board of Urology (ABU) and Editor of the "Journal of Urology".

 In 2003, the University of Virginia awarded Dr. Steers the Hovey Dabney Professorship.

 In 2004 Dr. Steers initiated the Charlottesville Men’s Four Miler road race in Virginia to raise funds for men’s health.

 Dr. Steers was a viticulturist aficionado, he co-owned Well Hung Vineyard in Charlottesville.

 He also authored YOURometer an iPhone app.

 used to record urological related symptoms.
</item 2>

<item 3>
Speedway Motorsports
Speedway Motorsports, Inc. (SMI) is an American corporation that owns and manages racing facilities that host NASCAR, IndyCar Series, NHRA, World of Outlaws and
other motor racing series.

 The company's headquarters are located at Charlotte Motor Speedway, in the suburbs of Charlotte, NC.

 SMI owns nine racing facilities with a combined seating capacity of approximately 885,000.

 In addition to operating racetracks, SMI owns Performance Racing Network (PRN), U.S. Legends Cars International, and co-owns Motorsports Authentics.
</item 3>

<item 4>
Bill Steers Men's 4-Miler
The Bill Steers Men's 4-Miler (formerly Charlottesville Men's Four Miler) is the only all men's run in the Charlottesville area.

 The race was rededicated as a tribute to William D. Steers in 2015.

 It is an annual event hosted by the Department of Urology at the University of Virginia, and the Charlottesville Track Club.

 The event has also been sponsored by Panera Bread, BMW of Charlottesville, Starbucks, Pepsi and the City of Charlottesville.

 The City of Charlottesville also hosts the Women's Four Miler to benefit the UVA Cancer Center Breast Care Program.

 The event, held continuously since 2004, was conceived by William D. Steers with the purpose of raising awareness on men's health issues; to encourage men to
take control of their health, and become more physically active.
</item 4>

<item 5>
List of fast food restaurant chains
The following is a list of notable current and former fast food restaurant chains, as distinct from fast casual restaurants (see List of casual dining
restaurant chains), coffeehouses (see List of coffeehouse chains), ice cream parlors (see List of ice cream parlor chains), and pizzerias (see List of pizza
chains).
</item 5>

<item 6>
1982 U.S. Pro Indoor – Doubles
Marty Riessen and Sherwood Stewart were the defending champions, but Riessen did not participate this year.

 Stewart partnered Ferdi Taygan, finishing runner-up.
</item 6>

<item 7>
Team Hole in the Wall
Team Hole in the Wall is an athletic fundraising initiative managed by the Hole in the Wall Gang Camp.

 Amateur athletes join up to raise a specified amount of funds and receive entrance to a marathon, bike ride or other athletic event in support of seriously ill
children served by The Hole in the Wall Gang Camp or one of its associated camps around the world.

 Established in 2005, Team Hole in the Wall offers entrance into more than two dozen marathons and cycling events, including the New York City Marathon, Boston
Marathon and AngelRide cycling event in Connecticut.

 New Canaan resident and Newman's Own Vice President of Marketing Michael “Mike” Havard ran in the ING New York City Marathon prior to 2004, but in that year he
decided to use his participation to raise funds for The Hole in the Wall Gang Camp, raising nearly $40,000.

 The next year, he served as captain of the first Team Hole in the Wall team of 40 runners, raising $150,000.

 The number of Team Hole in the Wall members and events has risen each year since.

 In 2010, more than 1,800 Team Hole in the Wall members are expected to participate in 20 athletic events.
</item 7>

<item 8>
Panera Bread is a U.S.–Canada bakery-café chain headquartered near St. Louis, where it is called Saint Louis Bread Company. Indian entrepreneur Prem Ganapathy
founded Dosa Plaza, growing it to 45 outlets across four countries. Quebec’s independently franchised La Belle Province is sometimes open 24 hours. Gino’s
Hamburgers began in Baltimore in 1957 and relaunched in 2010. West Virginia-based Tudor’s Biscuit World serves breakfast and homestyle
</item 8>

<item 9>
The material surveys fast-casual, casual-dining, and fast-food chains. Chipotle, listed as CMG, serves tacos and burritos internationally; McAlister’s has 400+
U.S. delis; Singapore-founded 4FINGERS sells crispy chicken across four countries; Captain D’s specializes in seafood; and Aladdin’s Eatery serves Lebanese
food. Other examples include global fried-chicken giant KFC, India’s Nirula’s, historic Chicken in the Rough,
</item 9>

<item 10>
McAlister's Deli
McAlister's Deli is an American chain of fast casual restaurants founded in 1989 in Oxford, Mississippi by retired dentist Dr. Don Newcomb.

 There are currently over 400 locations in 26 states, ranging from Virginia in the East to Florida in the South to Arizona in West to Michigan in the North.

 The menu includes deli sandwiches, "Texas-size" spuds (baked potatoes), soups, salads, and desserts, as well as catering items such as sandwich trays and boxed
lunches.

 The chain is also known for its McAlister's Famous Sweet Tea, which is available by the glass or by the gallon.
</item 10>

<item 11>
Gino's Hamburgers
Gino's Hamburgers was a fast-food restaurant chain founded in Baltimore, Maryland, by Baltimore Colts defensive end Gino Marchetti and running back Alan Ameche,
along with their close friend Louis Fischer, in 1957.

 A new group of restaurants under the Gino's name involving some of the principals of the original chain was started in 2010.
</item 11>

<item 12>
Terry Baker
Terry Wayne Baker (born May 5, 1941) is a former American football and basketball player.

 He played college football and college basketball at the Oregon State University.

 He played as a quarterback for the Oregon State Beavers football team from 1960 to 1962, winning the Heisman Trophy as senior.

 In the spring of his senior year, he played in the Final Four of the 1963 NCAA Men's Division I Basketball Tournament with the Oregon State Beavers men's
basketball team.

 To date, he is the only athlete to win a Heisman Trophy and play in the Final Four.

 Baker was the first overall pick in the 1963 NFL draft and played with the Los Angeles Rams of the National Football League (NFL) from 1963 to 1965.

 He then played for one season in the Canadian Football League (CFL) with the Edmonton Eskimos, in 1966.

 Baker was inducted into the College Football Hall of Fame in 1982.
</item 12>

<item 13>
Brian MacLaren
Brian MacLaren (born 21 December 1943) is a Canadian sprinter.

 He competed in the men's 400 metres at the 1972 Summer Olympics.

 He finished second in the 1967 Pan American Games 4 × 400 metres relay (with Bill Crothers, Ross MacKenzie, and Robert McLaren) and third in the 1967 Pan
American Games 800 metres.

 He won a silver medal in the 1966 British Empire and Commonwealth Games 4 x 440 yards relay with Don Domansky, Ross MacKenzie and Bill Crothers.
</item 13>

<item 14>
Panera Bread
Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.

 Its headquarters are in Sunset Hills, Missouri, a suburb of St. Louis, and operates as Saint Louis Bread Company in the St. Louis metropolitan area.

 Offerings include soups, salads, pasta, sandwiches, specialty drinks, and bakery items.
</item 14>

<item 15>
Chipotle Mexican Grill
Chipotle Mexican Grill, Inc. ( ) is an American chain of fast casual restaurants in the United States, United Kingdom, Canada, Germany, and France, specializing
in tacos and Mission-style burritos. Its name derives from "chipotle", the Nahuatl name for a smoked and dried jalapeño chili pepper.

 The company trades on the New York Stock Exchange under the ticker symbol CMG.
</item 15>

<item 16>
Aladdin's Eatery
Aladdin's Eatery is a chain of franchised restaurants in the American Midwest and South-East, specializing in Lebanese cuisine.

 Adapted to American tastes, the sites are fast casual restaurants that also offer take out.
</item 16>

<item 17>
Tudor's Biscuit World
Tudor's Biscuit World is a restaurant chain based in Huntington, West Virginia, most commonly found in West Virginia.

 Many West Virginia locations share a building with Gino's Pizza and Spaghetti, although the chain is more extensive than Gino's (which is exclusive to West
Virginia), having locations in southern Ohio, eastern Kentucky, and southwestern Virginia.

 In 2016 a franchise was opened in Panama City, Florida.

 Tudor's serves biscuits, biscuit sandwiches, homestyle breakfasts and dinners, muffins, and several side dishes.

 The chain was originally based in Charleston, West Virginia and many of the biscuit sandwiches are named for sports teams of interest in that area, including
teams at Marshall University, West Virginia University, and The University of Charleston.
</item 17>

<item 18>
Santa Barbara International Marathon
The Santa Barbara International Marathon and Half Marathon is an annual race that takes place in Goleta, California and Santa Barbara, California.

 The inaugural race was on December 6, 2009.

 For the last five years the Santa Barbara City College has been the official host for the finish line and general operations.

 Rusty and June Snow are the co-directors of the race with Dan Campbell as the technical director.

 The Snow's moved from the East Coast and wanted to bring a marathon to Santa Barbara.

 After a few years of getting the race approved and organized it was finally set to happen in 2009, Rusty Snow states, “I learned to be stubborn from running
marathons.”

 The Santa Barbara International Marathon course serves as a Boston Marathon qualifier.
</item 18>

<item 19>
Papa Murphy's
Papa Murphy's, a business based in Vancouver, Washington, United States, is a take-and-bake pizza company.

 It began in 1995 as the merger of two take-and-bake pizza companies: Papa Aldo's Pizza (founded in 1981) and Murphy's Pizza (founded in 1981).

 The company and its franchisees operate more than 1,300 outlets in the United States and Canada.

 Papa Murphy's is the fifth-largest pizza chain in the United States.
</item 19>

<item 20>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 20>
=== END ITEM id=6dedb42b72663bbf ===
