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

This file has 1 items.

=== ITEM id=978c6e74b4a257aa ===
Gold sentences and facts:
Sentence 0: In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The Carolina Hurricanes NHL hockey team is also located in the city.
  Fact 0.0: In Raleigh many tourists visit the Capital.
  Fact 0.1: In Raleigh many tourists visit the African American Cultural Complex.
  Fact 0.2: In Raleigh many tourists visit the Contemporary Art Museum of Raleigh.
  Fact 0.3: In Raleigh many tourists visit the Gregg Museum of Art & Design at NCSU.
  Fact 0.4: In Raleigh many tourists visit Haywood Hall House & Gardens.
  Fact 0.5: In Raleigh many tourists visit Marbles Kids Museum.
  Fact 0.6: In Raleigh many tourists visit the North Carolina Museum of Art.
  Fact 0.7: In Raleigh many tourists visit the North Carolina Museum of History.
  Fact 0.8: In Raleigh many tourists visit the North Carolina Museum of Natural Sciences.
  Fact 0.9: In Raleigh many tourists visit the North Carolina Sports Hall of Fame.
  Fact 0.10: In Raleigh many tourists visit the Raleigh City Museum.
  Fact 0.11: In Raleigh many tourists visit the J. C. Raulston Arboretum.
  Fact 0.12: In Raleigh many tourists visit the Joel Lane House.
  Fact 0.13: In Raleigh many tourists visit the Mordecai House.
  Fact 0.14: In Raleigh many tourists visit Montfort Hall.
  Fact 0.15: In Raleigh many tourists visit the Pope House Museum.
  Fact 0.16: The Carolina Hurricanes NHL hockey team is located in Raleigh.
Sentence 1: The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few days afterwards, with the Stanley Cup Finals held in early June.
  Fact 1.0: The 2018–19 NHL season will be the 102nd season of operation of the National Hockey League.
  Fact 1.1: The 2018–19 NHL season will be the 101st season of play of the National Hockey League.
  Fact 1.2: 31 teams will compete in the 2018–19 NHL season.
  Fact 1.3: The 2018–19 NHL regular season will be an 82-game regular season.
  Fact 1.4: The 2018–19 NHL regular season is scheduled to begin on October 3, 2018.
  Fact 1.5: The 2018–19 NHL regular season is scheduled to end on April 6, 2019.
  Fact 1.6: The 2019 Stanley Cup playoffs will begin a few days after the 2018–19 regular season ends.
  Fact 1.7: The 2019 Stanley Cup Finals are held in early June.

Retrieved items:
<item 1>
2018 NFL season
The 2018 NFL season is the 99th season of the National Football League (NFL). The season began on September 6, 2018 with the NFL Kickoff Game with the defending
Super Bowl LII champion Philadelphia Eagles defeating the Atlanta Falcons 18 -- 12. The season will conclude with Super Bowl LIII, the league's championship
game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 1>

<item 2>
Brett Pesce
Brett Pesce (born November 15, 1994) is an American professional ice hockey defenseman currently playing for the Carolina Hurricanes of the National Hockey
League (NHL). He was drafted 66th overall by the Hurricanes in the 2013 NHL Entry Draft.
</item 2>

<item 3>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 3>

<item 4>
Nathan Gerbe
Nathan David Gerbe (born July 24, 1987) is an American professional ice hockey player currently playing for the Cleveland Monsters of the American Hockey League
(AHL) while under contract to the Columbus Blue Jackets of the National Hockey League (NHL). He previously played with Genève - Servette HC of the National
League (NL) and for the Carolina Hurricanes and the Buffalo Sabres in the National Hockey League (NHL). At only 5 feet and 4 inches, he is the shortest player
in the NHL.
</item 4>

<item 5>
1957–58 AHL season
The 1957–58 AHL season was the 22nd season of the American Hockey League. Six teams each played 70 games in their schedules. The Hershey Bears finished first
overall in the regular season, and won their second Calder Cup championship.
</item 5>

<item 6>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 6>

<item 7>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 7>

<item 8>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 8>

<item 9>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game
with the defending Super Bowl LII champion Philadelphia Eagles hosting the Atlanta Falcons. The season will conclude with Super Bowl LIII, the league's
championship game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 9>

<item 10>
Adam Burt
Burt played four seasons for the Ontario Hockey League's North Bay Centennials before joining the Whalers organization. He made his NHL debut for Hartford in
the 1988–89 season, and he remained with the franchise through its transformation into the Carolina Hurricanes in 1997. Burt parted ways with the Hurricanes on
March 6, 1999, when he was traded to the Philadelphia Flyers in exchange for Andrei Kovalenko. Burt played his final NHL season with the Atlanta Thrashers in
2000–01.
</item 10>

<item 11>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set begin on September 6, 2018 with the NFL Kickoff Game,
likely to be hosted by the defending Super Bowl LII champion. The season will conclude with Super Bowl LIII, the league's championship game, on February 3, 2019
at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 11>

<item 12>
1942–43 AHL season
The 1942–43 AHL season was the seventh season of the American Hockey League. Seven teams played 56 games each in the schedule, while an eighth team, the New
Haven Eagles ceased operations 32 games into the season, in January 1943. The Buffalo Bisons won the F. G. "Teddy" Oke Trophy as the Western Division champions,
and their first Calder Cup as league champions.
</item 12>

<item 13>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 13>

<item 14>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 14>

<item 15>
Charlotte Rangers
The Charlotte Rangers, based in Port Charlotte, Florida, were an American minor league baseball team that existed from 1987 through 2002. The team played at
Charlotte County Stadium as a Class A Florida State League affiliate of the Texas Rangers, who at the time made their spring training base in Port Charlotte.
</item 15>

<item 16>
Atlanta Falcons
The Falcons moved into their new home, the Mercedes - Benz Stadium, this season. Their first game ever played at the new stadium was a preseason loss to the
Arizona Cardinals. The first regular season game at the new stadium was a rematch of the 2016 -- 17 NFC Championship, with Atlanta defeating Green Bay 34 -- 23.
Their first loss of the season was a 23 -- 17 home defeat to the Buffalo Bills in week 4. The team returned to the playoffs with a 10 - 6 record (albeit with a
third - place finish in the NFC South). The Falcons defeated the Los Angeles Rams 26 - 13 in the Wild Card round, but their 2017 season came to an end a week
later in the Divisional Playoff round at the hands of the eventual Super Bowl champion Philadelphia Eagles 15 - 10.
</item 16>

<item 17>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 17>

<item 18>
Pittsburgh Condors
The Pittsburgh Condors were a professional basketball team in the original American Basketball Association. Originally called the Pittsburgh Pipers, they were a
charter franchise of the ABA and captured the first league title. The team played their home games in Pittsburgh's Civic Arena.
</item 18>

<item 19>
2005–06 SPHL season
The 2005–06 Southern Professional Hockey League season was the second season of the Southern Professional Hockey League. The regular season began October 21,
2005, and ended April 12, 2006, after a 56-game regular season and a six-team playoff. The Knoxville Ice Bears won their first SPHL championship.
</item 19>

<item 20>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 20>

<item 21>
Dolphins–Patriots rivalry
863 9 September 7, 2014 Sun Life Stadium Dolphins Patriots 33 -- 20 Patriots 7 -- 2 70,630 10 December 14, 2014 Gillette Stadium Patriots Dolphins 41 -- 13
Patriots 8 -- 2 68,756 11 October 29, 2015 Gillette Stadium Patriots Dolphins 36 -- 7 Patriots 9 -- 2 66,829 12 January 1, 2016 Sun Life Stadium Dolphins
Patriots 20 -- 10 Patriots 9 -- 3 62,918 13 October 8, 2016 Gillette Stadium Patriots Dolphins 31 -- 24 Patriots 10 -- 3 68,756 14 January 1, 2017 Hard Rock
Stadium Patriots Dolphins 35 -- 14 Patriots 11 -- 3 66,163 15 October 21, 2017 Gillette Stadium Patriots Dolphins 35 -- 17 Patriots 12 -- 3 65,878 16 December
23, 2017 Hard Rock Stadium Dolphins Patriots 27 -- 20 Patriots 12 -- 4 65,548 17 September 21,
</item 21>

<item 22>
2017 NHL Entry Draft
The New Jersey Devils, Philadelphia Flyers, and Dallas Stars won the draft lotteries that took place on April 29, 2017, giving them the first, second and third
picks overall. New Jersey moved up four spots to earn the first selection, while Philadelphia and Dallas moved up from the thirteenth and eighth spots,
respectively. In the process, the Colorado Avalanche, Vancouver Canucks, Vegas Golden Knights, and Arizona Coyotes were each knocked down three places from
first, second, third and fourth overall, respectively, while the Buffalo Sabres and Detroit Red Wings dropped two spots and the Florida Panthers, Los Angeles
Kings, Carolina Hurricanes, and Winnipeg Jets each dropped one place.
</item 22>

<item 23>
2017 NHL Expansion Draft
The 2017 NHL Expansion Draft was an expansion draft conducted by the National Hockey League on June 18 -- 20, 2017 to fill the roster of the league's expansion
team for the 2017 -- 18 season, the Vegas Golden Knights. The team's selections were announced on June 21 during the NHL Awards ceremony at T - Mobile Arena.
</item 23>

<item 24>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game, to
be hosted by the defending Super Bowl LII champion Philadelphia Eagles. The season will conclude with Super Bowl LIII, the league's championship game, on
February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 24>

<item 25>
NHL on ABC
The NHL on ABC is the branding formerly used for broadcasts of National Hockey League (NHL) games televised on the American Broadcasting Company (ABC) in the
United States. The network first broadcast NHL games during the 1992–93 season under a time-buy agreement with ESPN; ABC resumed regular season game telecasts
on February 6, 2000, as part of a joint contract with ESPN that also gave ABC the rights to select games from each round of the Stanley Cup playoffs.
</item 25>

<item 26>
2018 ACC Men's Basketball Tournament
The 2018 ACC Men's Basketball Tournament was the postseason men's basketball tournament for the Atlantic Coast Conference held at Barclays Center in Brooklyn,
New York from March 6 -- 10, 2018. It was the 65th annual edition of the tournament, and the second year in a row being held at Barclays Center. The Virginia
Cavaliers entered the tournament as the top seed, with a 17 -- 1 conference record (28 -- 2 overall) under the guidance of Tony Bennett. UVA also began the
tournament unanimously ranked No. 1 in the country in both major polls.
</item 26>

<item 27>
Season structure of the NHL
The season structure of the National Hockey League (NHL) is divided into the regular season and the Stanley Cup playoffs. In the regular season, which generally
runs from early October through early April, teams play 82 games which determine their standings. The three highest - placed teams in each division and two wild
card teams per conference enter the playoff elimination tournament to determine the Stanley Cup champion.
</item 27>

<item 28>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 28>

<item 29>
Super Bowl XXXVIII
Super Bowl XXXVIII Carolina Panthers (NFC) New England Patriots (AFC) 29 32 Total CAR 0 10 0 19 29 NE 0 14 0 18 32 Date February 1, 2004 (2004 - 02) Stadium
Reliant Stadium, Houston, Texas MVP Tom Brady, Quarterback Favorite Patriots by 7 Referee Ed Hochuli Attendance 71,525 Future Hall of Famers Patriots: None
Panthers: None Ceremonies National anthem Beyoncé Coin toss Earl Campbell, Ollie Matson, Don Maynard, Y.A. Tittle, Mike Singletary, Gene Upshaw Halftime show
Jessica Simpson, Ocean of Soul, Spirit of Houston, Janet Jackson, Justin Timberlake, P. Diddy, Kid Rock, and Nelly TV in the United States Network CBS
Announcers Greg Gumbel, Phil Simms, Armen Keteyian and Bonnie Bernstein Nielsen ratings 41.3 (est. 89.8 million viewers) Market share 63 Cost of 30 - second
commercial $2.2 million ← XXXVII Super Bowl XXXIX →
</item 29>

<item 30>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 30>

<item 31>
Pictou County Wellness Centre
Three hockey teams play in the Pictou County Wellness Centre. The teams are, the Pictou County Crushers of the Maritime Junior Hockey League, the Weeks Major
Midgets and the Scotsburn Major Bantam Crushers. The rinks also hosts the Banatam Memorial hockey tournament annually.
</item 31>

<item 32>
Charlotte 49ers
The Charlotte 49ers represent the NCAA Division I sports teams of the University of North Carolina at Charlotte. A founding member of Conference USA (C-USA),
Charlotte rejoined the conference in 2013 after spending eight years as a member of the Atlantic 10 Conference. Previously, Charlotte was a charter member of
the Sun Belt Conference and was a member of the Metro Conference.
</item 32>

<item 33>
Opening Day
Opening Day is the day on which professional baseball leagues begin their regular season. For Major League Baseball and most of the minor leagues, this day
typically falls during the first week of April.
</item 33>

<item 34>
Bryan Bickell
Bryan Bickell (born March 9, 1986) is a Canadian retired professional ice hockey player who played for the Chicago Blackhawks and the Carolina Hurricanes of the
National Hockey League (NHL). He won the Stanley Cup with the Chicago Blackhawks in 2013 and 2015, and played in four early playoff games during the team's run
to the 2010 Stanley Cup championship. Bickell spent nearly 10 years with the Blackhawks organization before being traded to the Hurricanes before the season. He
was diagnosed with multiple sclerosis later that year and retired from playing hockey at the end of the season.
</item 34>

<item 35>
Hamburg Sea Devils
The Hamburg Sea Devils were an American football team that played in NFL Europa from 2005 to 2007. They played their home games at Hamburg's Volksparkstadion
(also home to the German football team Hamburger SV). They played their first game on 2 April 2005 losing 24–23 to the Cologne Centurions (who were the newest
NFL Europe franchise before the Sea Devils). The Sea Devils' first win came in Week 3 of the 2005 season, with a 31–24 home victory over the then-struggling
Rhein Fire.
</item 35>

<item 36>
2000–01 WPHL season
The 2000-01 Western Professional Hockey League season was the fifth and final season of the Western Professional Hockey League, a North American minor pro
league. 14 teams participated in the regular season, and the Bossier-Shreveport Mudbugs were the league champions.
</item 36>

<item 37>
2012–13 Premier League
The 2012–13 Premier League (known as the Barclays Premier League for sponsorship reasons) was the 21st season of the Premier League, the English professional
league for association football clubs, since its establishment in 1992. The fixture schedule was released on 18 June 2012. The season began on 18 August 2012
and ended on 19 May 2013.
</item 37>

<item 38>
Jersey Shore (TV series)
Jersey Shore is an American reality television series which ran on MTV from December 3, 2009 to December 20, 2012 in the United States. The series follows the
lives of eight housemates spending their summer at the Jersey Shore in the U.S. state of New Jersey. Season 2 followed the cast escaping the cold northeast
winter to Miami Beach, Florida, with Season 3 returning to the Jersey Shore. The fourth season, filmed in Italy, premiered on August 4, 2011. The show returned
for a fifth season, at Seaside Heights, New Jersey on January 5, 2012. The fifth - season finale aired on March 15, 2012. On March 19, 2012, MTV confirmed that
the series would return for their sixth season. On August 30, 2012, MTV announced that the Jersey Shore would end after the sixth season, which premiered on
October 4. The series finale aired on December 20, 2012.
</item 38>

<item 39>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 39>

<item 40>
List of Canada hurricanes
October 29 -- 30, 2012: Hurricane Sandy crossed into Canada on October 29 through to early October 30, bringing heavy rain, high winds, and in some places,
snow, to Ontario, Quebec and the Maritimes.
</item 40>

<item 41>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 41>

<item 42>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 42>

<item 43>
Sandy McCarthy
Sandy McCarthy (born June 15, 1972) is a Canadian retired professional ice hockey right winger who played 11 seasons in the National Hockey League (NHL) with
the Calgary Flames, Tampa Bay Lightning, Philadelphia Flyers, Carolina Hurricanes, New York Rangers and Boston Bruins.
</item 43>

<item 44>
Hanover
Hannover 96 (nickname Die Roten or 'The Reds') is the top local football team that plays in the Bundesliga top division. Home games are played at the HDI-Arena,
which hosted matches in the 1974 and 2006 World Cups and the Euro 1988. Their reserve team Hannover 96 II plays in the fourth league. Their home games were
played in the traditional Eilenriedestadium till they moved to the HDI Arena due to DFL directives. Arminia Hannover is another very traditional soccer team in
Hanover that has played in the first league for years and plays now in the Niedersachsen-West Liga (Lower Saxony League West). Home matches are played in the
Rudolf-Kalweit-Stadium.
</item 44>

<item 45>
Original Six
Part of a series on the History of the NHL National Hockey League Founding (1917 -- 1942) Original Six (1942 -- 1967) Expansion era (1967 -- 1992) Modern era
(1992 -- present) Ice hockey portal
</item 45>

<item 46>
NFL regular season
From 1961 through 1977, the NFL schedule consisted of fourteen regular season games played over fourteen weeks, except in 1966. Opening weekend typically was
the weekend after Labor Day, or rarely two weekends after Labor Day. Teams played six or seven exhibition games. In 1966 (and 1960), the NFL had an odd number
of franchises, so one team was idle each week. In 1978, the league changed the schedule to include sixteen regular season games and four exhibition games. From
1978 through 1989, the sixteen games were played over sixteen weeks.
</item 46>

<item 47>
Opening Day
Major League Baseball had most of its teams open the 2011 season on a Thursday (March 31) or Friday (April 1) rather than the traditional Monday, in order to
prevent the World Series from extending into November. Similarly, most teams opened the 2012 season on Thursday (April 5) or Friday (April 6). However,
subsequent seasons through 2017 returned to Monday openers for most teams. For the 2018 season, all 30 teams were scheduled to open the season on Thursday,
March 29 (the earliest domestic start for a regular season in MLB history, and the first time since 1968 that all major league teams were scheduled to start the
season on the same day, although two games were subsequently rained out and postponed to Friday, March 30).
</item 47>

<item 48>
Alexander Salák
On May 29, 2009, Alexander Salák was signed by the Florida Panthers of the NHL. He was assigned to their AHL farm team, the Rochester Americans after training
camp. He was recalled by the Panthers and made his NHL debut on October 9, 2009 in a relief role in a game against the Carolina Hurricanes. On August 13, 2010,
Alexander Salák was loaned to Färjestad BK of the Swedish Elite League for the 2010-11 season.
</item 48>

<item 49>
Premier League
The Premier League is particularly popular in Asia, where it is the most widely distributed sports programme. In Australia, Fox Sports broadcasts almost all of
the season's 380 matches live, and Foxtel gives subscribers the option of selecting which Saturday 3pm match to watch. In India, the matches are broadcast live
on STAR Sports. In China, the broadcast rights were awarded to Super Sports in a six-year agreement that began in the 2013–14 season. As of the 2013–14 season,
Canadian broadcast rights to the Premier League are jointly owned by Sportsnet and TSN, with both rival networks holding rights to 190 matches per season.
</item 49>

<item 50>
Ice hockey at the 2018 Winter Olympics – Men's tournament
The men's tournament in ice hockey at the 2018 Winter Olympics was held in Gangneung, South Korea between 14 and 25 February 2018. Twelve countries qualified
for the tournament; eight of them did so automatically by virtue of their ranking by the International Ice Hockey Federation, one, South Korea, automatically
qualified as hosts, while the three others took part in a qualification tournament.
</item 50>

<item 51>
Challenge Cup
Challenge Cup Current season or competition:: 2017 Challenge Cup Sport Rugby league Instituted 1896 Inaugural season 1896 -- 97 Number of teams 100 + Countries
England Wales Scotland France Canada Winners Hull (5th title) (2017) Most titles Wigan (19 titles) Website challenge cup Broadcast partner Sky Sports BBC
Related competition Super League Championship League 1 National Conference League
</item 51>

<item 52>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 52>

<item 53>
New Orleans Saints
The New Orleans Saints are a professional American football team based in New Orleans, Louisiana. The Saints currently compete in the National Football League
(NFL) as a member of the league's National Football Conference (NFC) South division. The team was founded by John W. Mecom Jr., David Dixon and the city of New
Orleans. The Saints began play in Tulane Stadium in 1967.
</item 53>

<item 54>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 54>

<item 55>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 55>

<item 56>
Ottawa Champions
The Ottawa Champions Baseball Club (French: Les Champions d'Ottawa) is a professional baseball team based in Ottawa, Ontario, Canada. The Champions made their
debut as a member of the Canadian American Association of Professional Baseball (Can - Am League) in 2015. They won their first league championship in 2016
defeating the Rockland Boulders 3 - 2 after being down 2 - 0 in the series, winning game 5, 3 - 1 with a complete game win by Austin Chrismon. They play their
home games at Raymond Chabot Grant Thornton Park. The Champions mascot is Champ.
</item 56>

<item 57>
Dolphins–Patriots rivalry
No. Date Location Winning team Losing team Score Series Attendance October 4, 2010 Sun Life Stadium Patriots Patriots 41 -- 14 Patriots 1 -- 0 69,090 January 2,
2011 Gillette Stadium Patriots Dolphins 38 -- 7 Patriots 2 -- 0 68,756 September 12, 2011 Sun Life Stadium Patriots Dolphins 38 -- 24 Patriots 3 -- 0 66,860
December 24, 2011 Gillette Stadium Patriots Dolphins 27 -- 24 Patriots 4 -- 0 68,756 5 December 2, 2012 Sun Life Stadium Patriots Dolphins 23 -- 16 Patriots 5
-- 0 72,114 6 December 30, 2012 Gillette Stadium Patriots Dolphins 28 -- 0 Patriots 6 -- 0 68,736 7 October 27, 2013 Gillette Stadium Patriots Dolphins 27 -- 17
Patriots 7 -- 0 68,736 8 December 15, 2013 Sun Life Stadium Dolphins Patriots 24 -- 20 Patriots 7 -- 1 71,863 9 September 7,
</item 57>

<item 58>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 58>

<item 59>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 59>

<item 60>
Canadian Football League
The Canadian Football League (CFL; French: Ligue canadienne de football, LCF) is a professional sports league in Canada. The CFL is the highest level of
competition in Canadian football. Its nine teams, which are located in nine separate cities, are divided into two divisions: the East Division, with four teams,
and the West Division with five teams.
</item 60>

<item 61>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 61>

<item 62>
North Carolina
The Appalachian Mountains are the coolest area of the state, with temperatures averaging in the low 40s and upper 30s °F (6–3 °C) for highs in the winter and
falling into the low 20s °F (−5 °C) or lower on winter nights. Relatively cool summers have temperatures rarely rising above 80 °F (27 °C). Average snowfall in
many areas exceeds 30 in (76 cm) per year, and can be heavy at the higher elevations; for example, during the Blizzard of 1993 more than 60 in (152 cm) of snow
fell on Mount Mitchell over a period of three days. Mount Mitchell has received snow in every month of the year.
</item 62>

<item 63>
Nolan Pratt
Nolan Pratt was selected in the 5th round, 115th overall, in the 1993 NHL Entry Draft by the Hartford Whalers from the Portland Winter Hawks of the Western
Hockey League. Pratt made his NHL debut in the 1996–97 season with the Hartford Whalers, in the last year of the franchise. Pratt would then move with the team
to the Carolina Hurricanes.
</item 63>

<item 64>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 64>

<item 65>
Marty Murray
Marty Murray (born February 16, 1975) is a Canadian former professional ice hockey centre who played eight seasons in the National Hockey League (NHL) for the
Calgary Flames, Philadelphia Flyers, Carolina Hurricanes and Los Angeles Kings. He is currently the head coach of the Minot Minotauros.
</item 65>

<item 66>
North Carolina
In winter, the Piedmont is colder than the coast, with temperatures usually averaging in the upper 40s–lower 50s °F (8–12 °C) during the day and often dropping
below the freezing point at night. The region averages around 3–5 in (8–13 cm) of snowfall annually in the Charlotte area, and slightly more north toward the
Virginia border. The Piedmont is especially notorious for sleet and freezing rain. Freezing rain can be heavy enough to snarl traffic and break down trees and
power lines. Annual precipitation and humidity are lower in the Piedmont than in the mountains or the coast, but even at its lowest, the average is 40 in (1,020
mm) per year.
</item 66>

<item 67>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 67>

<item 68>
Premier League
Premier League Founded 20 February 1992 Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number of teams 20 Level on pyramid
Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA Champions League UEFA Europa League
Current champions Chelsea (5th title) (2016 -- 17) Most championships Manchester United (13 titles) TV partners Sky Sports and BT Sport (live matches) Sky
Sports and BBC (highlights) Website premierleague.com 2017 -- 18 Premier League
</item 68>

<item 69>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 69>

<item 70>
Brock McGinn
Brock McGinn (born February 2, 1994) is a Canadian professional ice hockey forward currently playing for the Carolina Hurricanes of the National Hockey League
(NHL). He was drafted 47th overall by the Hurricanes in the 2012 NHL Entry Draft.
</item 70>

<item 71>
Danny Biega
Danny Biega (born September 29, 1991) is a Canadian ice hockey defenceman who is currently an unrestricted free agent. He most recently played for the Carolina
Hurricanes of the National Hockey League (NHL). He was selected by the Hurricanes in the third round (67th overall) of the 2010 NHL Entry Draft. His brother is
Alex Biega of the Vancouver Canucks.
</item 71>

<item 72>
Cheaters
As of October 2016, Cheaters has started its seventeenth season. On June 2 2018 longtime Cheaters detective Detective Gomez posted on his YouTube page that they
will be filming new episodes of Cheaters and will begin to show new episodes in September 2018 after a long hiatus.
</item 72>

<item 73>
Basketball Wives LA
The sixth season of ``Basketball Wives LA ''was confirmed by VH1 with a premiere date of April 17, 2017. Filming started in October 2016 and Evelyn Lozada a
former cast member of Basketball Wives has confirmed her return on social media and via The Real where she severed as a guest host for a week. Jennifer Williams
also a former cast member of Basketball Wives has been spotted filming with cast member Tami Roman. Also this season four newbies Aja Metoyer, Keonna Green,
Bonnie - Jill Laflil, and Evelyn Lozada taking on the main cast replacing departing cast members Angel Brinks, LaTosha Duffey, Angel Love.
</item 73>

<item 74>
Los Angeles Kings
The Los Angeles Kings are a professional ice hockey team based in Los Angeles. They are members of the Pacific Division of the Western Conference of the
National Hockey League (NHL). The team was founded on June 5, 1967, after Jack Kent Cooke was awarded an NHL expansion franchise for Los Angeles on February 9,
1966, becoming one of the six teams that began play as part of the 1967 NHL expansion. The Kings played their home games at The Forum in Inglewood, California,
a suburb of Los Angeles, for thirty - two years, until they moved to the Staples Center in Downtown Los Angeles at the start of the 1999 -- 2000 season.
</item 74>

<item 75>
Autumn
In North America, traditionally autumn starts on September 21 and ends on December 21. It is considered to start with the September equinox (21 to 24 September)
and end with the winter solstice (21 or 22 December). Popular culture in the United States associates Labor Day, the first Monday in September, as the end of
summer and the start of autumn; certain summer traditions, such as wearing white, are discouraged after that date. As daytime and nighttime temperatures
decrease, trees shed their leaves. In traditional East Asian solar term, autumn starts on or around 8 August and ends on or about 7 November. In Ireland, the
autumn months according to the national meteorological service, Met Éireann, are September, October and November. However, according to the Irish Calendar,
which is based on ancient Gaelic traditions, autumn lasts throughout the months of August, September and October, or possibly a few days later, depending on
tradition. In Australia and New Zealand, autumn officially begins on 1 March and ends on 31 May.
</item 75>

<item 76>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 76>

<item 77>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 77>

<item 78>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 78>

<item 79>
1998 Milwaukee Brewers season
The Milwaukee Brewers' 1998 season was the first season for the franchise as a member of the National League. The Brewers finished in fifth in the NL Central,
28 games behind the Houston Astros, with a record of 74 wins and 88 losses. Before the 1998 regular season began, two new teams -- the Arizona Diamondbacks and
Tampa Bay Devil Rays -- were added by Major League Baseball. This resulted in the American League and National League having fifteen teams. However, in order
for MLB officials to continue primarily intraleague play, both leagues would need to carry a number of teams that was divisible by two, so the decision was made
to move one club from the AL Central to the NL Central.
</item 79>

<item 80>
2016 Atlantic hurricane season
The 2016 Atlantic hurricane season was the first above - average and costliest hurricane season since 2012. The season officially started on June 1 and ended on
November 30, though the first storm, Hurricane Alex which formed in the Northeastern Atlantic, developed on January 12, being the first hurricane to develop in
January since 1938. The final storm, Otto, crossed into the Eastern Pacific on November 25, a few days before the official end. Following Alex, Tropical Storm
Bonnie brought flooding to South Carolina and portions of North Carolina. Tropical Storm Colin in early June brought minor flooding and wind damage to parts of
the Southeastern United States, especially Florida. Hurricane Earl left 94 fatalities in the Dominican Republic and Mexico, 81 of which occurred in the latter.
In early September, Hurricane Hermine, the first hurricane to make landfall in Florida since Hurricane Wilma in 2005, brought extensive coastal flooding damage
especially to the Forgotten and Nature coasts of Florida. Hermine was responsible for five fatalities and about $550 million (2016 USD) in damage.
</item 80>

<item 81>
New Haven, Connecticut
New Haven has a history of professional sports franchises dating back to the 19th century and has been the home to professional baseball, basketball, football,
hockey, and soccer teams—including the New York Giants of the National Football League from 1973 to 1974, who played at the Yale Bowl. Throughout the second
half of the 20th century, New Haven consistently had minor league hockey and baseball teams, which played at the New Haven Arena (built in 1926, demolished in
1972), New Haven Coliseum (1972–2002), and Yale Field (1928–present).
</item 81>

<item 82>
Washington Capitals
The Washington Capitals are a professional ice hockey team based in Washington, D.C. They are members of the Metropolitan Division of the Eastern Conference of
the National Hockey League (NHL). The Capitals are owned by Monumental Sports & Entertainment, headed by Ted Leonsis. From 1974 to 1997 the Capitals played
their home games at the Capital Centre, in Landover, Maryland (a suburb of Washington, D.C.). In 1997 the team moved to the arena now called Capital One Arena,
their present home arena in Washington, D.C.
</item 82>

<item 83>
Ice hockey at the 2018 Winter Olympics – Women's tournament
2018 Winter Olympics Tournament details Host country South Korea Dates 10 -- 22 February Teams 8 Venue (s) 2 (in 1 host city) Final positions Champions United
States (2nd title) Runner - up Canada Third place Finland Fourth place Olympic Athletes from Russia Tournament statistics Matches played 22 Goals scored 109
(4.95 per match) Attendance 85,565 (3,889 per match) Scoring leader (s) Alina Müller (10 points) MVP Mélodie Daoust ← 2014 2022 →
</item 83>

<item 84>
North Carolina
In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood
Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North
Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The
Carolina Hurricanes NHL hockey team is also located in the city.
</item 84>

<item 85>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 85>

<item 86>
Super Bowl LV
Super Bowl LV, the 55th Super Bowl and the 51st modern - era National Football League (NFL) championship game, will decide the league champion for the 2020
season. The game is scheduled to be played on February 7, 2021 in Tampa, Florida (with the exact date pending potential changes to the NFL calendar). This will
be the fifth Super Bowl hosted by the Tampa area, with the last one being Super Bowl XLIII in 2009, and the third one held at Raymond James Stadium. The game
will be televised nationally by NBC. It will be the third time that the Super Bowl is in the same state in back to back years with Super Bowl LIV taking place
at Hard Rock Stadium in Miami Gardens, Florida.
</item 86>

<item 87>
2017 CFL season
2017 CFL season Regular season Duration June 22, 2017 -- November 4, 2017 Playoffs Start date November 12, 2017 East Champions Toronto Argonauts 2017 - 11 - 19
West Champions Calgary Stampeders 2017 - 11 - 19 105th Grey Cup Date November 26, 2017 Site TD Place Stadium, Ottawa Champions Toronto Argonauts 2016 ← CFL
seasons → 2018
</item 87>

<item 88>
Sports in Canada
Ice hockey, referred to as simply ``hockey '', is Canada's most prevalent winter sport, its most popular spectator sport, and its most successful sport in
international competition. It is Canada's official national winter sport. Lacrosse, a sport with Indigenous origins, is Canada's oldest and official summer
sport. Canadian football is Canada's second most popular spectator sport, being the most popular in the prairie provinces. The Canadian Football League's annual
championship, the Grey Cup, is one of the country's largest annual sports events. While other sports have a larger spectator base, Association football, known
in Canada as soccer in both English and French, has the most registered players of any team sport in Canada. Professional teams exist in many cities in Canada.
Statistics Canada reports that the top ten sports that Canadians participate in are golf, ice hockey, swimming, soccer, basketball, baseball, volleyball, skiing
(downhill and alpine), cycling and tennis.
</item 88>

<item 89>
2016 Chicago Cubs season
They began the season on April 4, 2016 at the Los Angeles Angels and finished the regular season on October 2, 2016 at the Cincinnati Reds. The Cubs finished
with the best record in Major League Baseball and won their first National League Central title since the 2008 season, winning by 171⁄2 games. The team also
reached the 100 - win mark for the first time since 1935 and won 103 total games, the most wins for the franchise since 1910.
</item 89>

<item 90>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 90>

<item 91>
2017 NHL Entry Draft
Since the 2012 -- 13 NHL season all teams not qualifying for the Stanley Cup playoffs have a ``weighted ''chance at winning the first overall selection.
Beginning with the 2014 -- 15 NHL season the NHL changed the weighting system that was used in previous years. Under the new system the odds of winning the
draft lottery for the four lowest finishing teams in the league decreased, while the odds for the other non-playoff teams increased. The first three picks
overall in this draft were awarded by lottery. The odds of winning the second and third draws increased on a proportional basis depending on which team won the
previous draw. In the 2017 draft lottery, the expansion Vegas Golden Knights had the same odds of winning the lottery as the team that finished with the third
fewest points in the 2016 -- 17 NHL season (this ended up being the Arizona Coyotes). Vegas earned the lowest possible pick that they could receive, and
selected sixth overall in the first - round and third in each subsequent round of this draft.
</item 91>

<item 92>
Hurricane Charley
Hurricane Charley was the first of four individual hurricanes to produce winds of at least 75 mph in Florida in a single season -- Frances, Ivan, and Jeanne. It
was the third named storm, the second hurricane, and the second major hurricane of the 2004 Atlantic hurricane season. Charley lasted from August 9 to August
15, and at its peak intensity it attained 150 mph (240 km / h) winds, making it a strong Category 4 hurricane on the Saffir - Simpson Hurricane Scale. It made
landfall in southwestern Florida at maximum strength, making it the strongest hurricane to hit the United States since Hurricane Andrew struck Florida in 1992.
</item 92>

<item 93>
California Golden Seals
The California Golden Seals were a professional ice hockey club that competed in the National Hockey League (NHL) from 1967 to 1976. Initially named the
California Seals, the team was renamed the Oakland Seals partway through the 1967–68 season (on December 8, 1967) and then to the California Golden Seals in
1970, after two games as the Bay Area Seals. The Seals were one of six teams added to the league as part of the 1967 NHL expansion. Based in Oakland,
California, they played their home games at the Oakland–Alameda County Coliseum Arena. The Seals were never successful at the gate, qualifying for the
postseason in only two of their nine seasons and failing to obtain a winning record in each, and eventually moved to Cleveland to become the Cleveland Barons in
1976. They are the only franchise from the 1967 expansion to not reach the Stanley Cup Finals.
</item 93>

<item 94>
North Carolina
In 2012, the state elected a Republican Governor (Pat McCrory) and Lieutenant Governor (Dan Forest) for the first time in more than two decades, while also
giving the Republicans veto-proof majorities in both the State House of Representatives and the State Senate. Several U.S. House of Representatives seats also
flipped control, with the Republicans holding nine seats to the Democrats' four. In the 2014 mid-term elections, Republican David Rouzer won the state's Seventh
Congressional District seat, increasing the congressional delegation party split to 10-3 in favor of the GOP.
</item 94>

<item 95>
National Hockey League
The National Hockey League (NHL; French: Ligue nationale de hockey -- LNH) is a professional ice hockey league in North America, currently comprising 31 teams:
24 in the United States and 7 in Canada. The NHL is considered to be the premier professional ice hockey league in the world, and one of the major professional
sports leagues in the United States and Canada. The Stanley Cup, the oldest professional sports trophy in North America, is awarded annually to the league
playoff champion at the end of each season.
</item 95>

<item 96>
Stargate Atlantis (season 1)
The first season of the television series "Stargate Atlantis" commenced airing on the Sci Fi Channel in the United States on July 16, 2004, concluded on The
Movie Network in Canada on January 31, 2005, and contained 20 episodes. The show was a spin off of sister show, "Stargate SG-1". "Stargate Atlantis"
re-introduced supporting characters from the "SG-1" universe, such as Elizabeth Weir and Rodney McKay among others. The show also included new characters such
as Teyla Emmagan and John Sheppard. The first season is about a military-science expedition team discovering Atlantis and exploring the Pegasus Galaxy. However,
there is no way to return home, and they inadvertently wake a hostile alien race known as the Wraith, whose primary goal is to gather a fleet to invade Atlantis
and find their new "feeding ground", Earth.
</item 96>

<item 97>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 97>

<item 98>
2018–19 NHL season
The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game
regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few
days afterwards, with the Stanley Cup Finals held in early June.
</item 98>

<item 99>
Grey's Anatomy (season 13)
The thirteenth season of the American television medical drama Grey's Anatomy premiered on September 22, 2016, in the United States on the American Broadcasting
Company (ABC), and consisted of 24 episodes. The season was ordered on March 3, 2016, along with ABC's other shows. The season is produced by ABC Studios, in
association with ShondaLand Production Company and The Mark Gordon Company; the showrunner being Shonda Rhimes.
</item 99>

<item 100>
Calle 7 (season 2)
The second season of Calle 7 began on Monday, August 3 of 2009. The new competitors were presented, and called "Challenging Team", they will team up to compete
against the well known "Team Calle 7" that includes the first season winner Francisco "Chapu" Puelles. The competition system is the same as the one utilized in
the first season; On Mondays and Wednesdays, the two teams compete in three events, each worth 100, 200 and 300 points. The winner of those days is saved from
competing in elimination, while the loser has to compete among themselves on Tuesdays and Thursdays to elect a nominated team member. The elimination
competition is on Fridays, and the loser leaves Calle 7 for ever. This season is formally presented Jean Philippe Cretton as the co-host of Calle 7.
</item 100>
=== END ITEM id=978c6e74b4a257aa ===
