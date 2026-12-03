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

=== ITEM id=0d5bc583af3f88a0 ===
Gold sentences and facts:
Sentence 0: Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961 Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent one season as Bromsgrove's assistant manager.
  Fact 0.0: Foster was born in South Yardley, Birmingham.
  Fact 0.1: Foster joined Birmingham City as a junior.
  Fact 0.2: Foster made his first team debut for Birmingham City at the age of 19 as a full back.
  Fact 0.3: For the next three seasons, Foster played occasionally for Birmingham City's first team.
  Fact 0.4: During those seasons, Foster played either at full back or as Trevor Smith's deputy at centre-half.
  Fact 0.5: Foster's most notable such appearance was in the first leg of the 1961 Inter-Cities Fairs Cup Final against A.S. Roma.
  Fact 0.6: Trevor Smith sustained an injury that resulted in him leaving Birmingham City.
  Fact 0.7: Foster took over at centre half after Trevor Smith's injury.
  Fact 0.8: Foster kept his place at centre half for another couple of seasons.
  Fact 0.9: Foster was used less frequently in his last two years at Birmingham City.
  Fact 0.10: Foster spent three months on loan at Crewe Alexandra.
  Fact 0.11: Foster made a permanent move to Plymouth Argyle, where he ended his Football League career.
  Fact 0.12: Foster went on to play for Chelmsford City.
  Fact 0.13: Foster went on to play for Bromsgrove Rovers.
  Fact 0.14: Foster spent one season as Bromsgrove Rovers' assistant manager.
Sentence 1: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened a silversmith's business after his retirement from the game.
  Fact 1.0: The Trophy was stolen from a display in the shop window of W. Shillcock, a football fitter, in Newton Row, Birmingham.
  Fact 1.1: The Trophy was stolen after the Final.
  Fact 1.2: The Trophy was never recovered, despite a £10 reward.
  Fact 1.3: According to the Police, the Trophy was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning.
  Fact 1.4: Cash was taken from a drawer along with the Trophy.
  Fact 1.5: The cup was replaced by a copy of the original.
  Fact 1.6: The copy was made by Howard Vaughton.
  Fact 1.7: Howard Vaughton is a former Aston Villa player.
  Fact 1.8: Howard Vaughton is an England international.
  Fact 1.9: Howard Vaughton opened a silversmith's business after his retirement from the game.
Sentence 2: Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup 1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final 27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
  Fact 2.0: On 5 November 1887 at Wellington Road, home team Aston Villa had a score of 4-0 in the FA Cup 2nd Round.
  Fact 2.1: On 23 March 1901 at Muntz Street, home team Small Heath had a score of 0-0 in the FA Cup Quarter Final.
  Fact 2.2: On 27 March 1901 at Villa Park, home team Aston Villa had a score of 1-0 in the FA Cup Quarter Final replay.
  Fact 2.3: On 23 May 1963 at St Andrew's, home team Birmingham City had a score of 3-1 in the League Cup Final 1st leg, with attendance 31,850.
  Fact 2.4: On 27 May 1963 at Villa Park, home team Aston Villa had a score of 0-0 in the League Cup Final 2nd leg, with attendance 37,921.
  Fact 2.5: On 27 September 1988 at St Andrew's, home team Birmingham City had a score of 0-2 in the League Cup 2nd Round 1st leg.
  Fact 2.6: On 12 October 1988 at Villa Park, home team Aston Villa had a score of 5-0 in the League Cup 2nd Round 2nd leg.
  Fact 2.7: On 9 November 1988 at Villa Park, home team Aston Villa had a score of 6-0 in the Full Members Cup 1st Round, with attendance 8,324.
  Fact 2.8: On 21 September 1993 at St Andrew's, home team Birmingham City had a score of 0-1 in the League Cup 2nd Round 1st leg, with attendance 27,815.
  Fact 2.9: On 6 October 1993 at Villa Park, home team Aston Villa had a score of 1-0 in the League Cup 2nd Round 2nd leg, with attendance 35,856.
  Fact 2.10: On 1 December 2010 at St Andrew's, home team Birmingham City had a score of 2-1 in the League Cup Quarter Final, with attendance 27,679.
  Fact 2.11: On 22 September 2015 at Villa Park, home team Aston Villa had a score of 1-0 in the League Cup 3rd Round, with attendance 34,442.

Retrieved items:
<item 1>
FIFA Women's World Cup
The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of Fédération Internationale
de Football Association (FIFA), the sport's global governing body. The competition has been held every four years since 1991, when the inaugural tournament,
then called the FIFA Women's World Championship, was held in China.
</item 1>

<item 2>
Newcastle United F.C.
Under Harvey, the club qualified for European competition for the first time after a good run in the 1967 -- 68 season and the following year won the 1969
Inter-Cities Fairs Cup Final, triumphing 6 -- 2 over two legs against Hungary's Újpest in the final.
</item 2>

<item 3>
World Snooker Championship
The World Snooker Championship is the leading snooker tournament both in terms of prestige and prize money. The first championship was held in 1927 and was won
by Joe Davis. Davis won the first 15 championships before retiring from the event, undefeated, after his 1946 success. In the 1950s snooker went into a period
of decline and the championship was not held after 1952, although an unofficial championship was held until 1957. In 1964 the championship was revived on a
challenge basis and in 1969 the championship became a knock - out event again. Since 1977 it has been played at the Crucible Theatre in Sheffield, England. The
tournament is currently played over 17 days and ends on the first Monday in May. In the modern era (since 1969), the best record is that of Stephen Hendry, who
won the title seven times. Steve Davis and Ray Reardon both won six times while Ronnie O'Sullivan has won five titles. The current champion is Mark Selby, who
has won the tournament three times.
</item 3>

<item 4>
Arena Football League
Plans for arena football were put on hold in 1982 as the United States Football League was launched. Foster left the NFL to accept a position in the USFL. He
eventually became executive vice-president with the Chicago Blitz, where he returned to his concept of arena football. In 1983, he began organizing the test
game in his spare time from his job with the Blitz. By 1985, the USFL had ceased football operations and he began devoting all his time to arena football, and
on April 27, 1986, his concept was realized when the test game was played.
</item 4>

<item 5>
Arsenal F.C.
For many years Arsenal's away colours were white shirts and either black or white shorts. In the 1969–70 season, Arsenal introduced an away kit of yellow shirts
with blue shorts. This kit was worn in the 1971 FA Cup Final as Arsenal beat Liverpool to secure the double for the first time in their history. Arsenal reached
the FA Cup final again the following year wearing the red and white home strip and were beaten by Leeds United. Arsenal then competed in three consecutive FA
Cup finals between 1978 and 1980 wearing their "lucky" yellow and blue strip, which remained the club's away strip until the release of a green and navy away
kit in 1982–83. The following season, Arsenal returned to the yellow and blue scheme, albeit with a darker shade of blue than before.
</item 5>

<item 6>
Challenge Cup
Challenge Cup Current season or competition:: 2017 Challenge Cup Sport Rugby league Instituted 1896 Inaugural season 1896 -- 97 Number of teams 100 + Countries
England Wales Scotland France Canada Winners Hull (5th title) (2017) Most titles Wigan (19 titles) Website challenge cup Broadcast partner Sky Sports BBC
Related competition Super League Championship League 1 National Conference League
</item 6>

<item 7>
1985 FA Cup Final
Late in the second half, Kevin Moran of Manchester United was sent off for a professional foul on Peter Reid, who was clean through on goal. He became the first
player to be dismissed in an FA Cup Final. Television cameras revealed that he had gone for the ball, and not for Peter Reid in the offending tackle. He was
later presented with the winner's medal that had at first been withheld. Had Everton won the match they would have completed an unprecedented Treble of League,
FA Cup and European Cup Winners' Cup.
</item 7>

<item 8>
1972 Federation Cup (tennis)
The 1972 Federation Cup was the tenth edition of the most important competition between national teams in women's tennis. 31 nations participated in the
tournament, which was held at Ellis Park in Johannesburg, South Africa from 20–25 March. South Africa defeated Great Britain in the final, in what was the first
final not featuring United States or Australia, giving South Africa their first title. South Africa became the first team other than United States or Australia
to win the Fed Cup.
</item 8>

<item 9>
Manchester United F.C.
Despite major signings, including Joe Jordan, Gordon McQueen, Gary Bailey, and Ray Wilkins, the team failed to achieve any significant results; they finished in
the top two in 1979–80 and lost to Arsenal in the 1979 FA Cup Final. Sexton was dismissed in 1981, even though the team won the last seven games under his
direction. He was replaced by Ron Atkinson, who immediately broke the British record transfer fee to sign Bryan Robson from West Bromwich Albion. Under
Atkinson, Manchester United won the FA Cup twice in three years – in 1983 and 1985. In 1985–86, after 13 wins and two draws in its first 15 matches, the club
was favourite to win the league, but finished in fourth place. The following season, with the club in danger of relegation by November, Atkinson was dismissed.
</item 9>

<item 10>
Dolphins–Patriots rivalry
548 17 September 21, 2018 Gillette Stadium Patriots Patriots 38 -- 7 Patriots 13 -- 4 65,878
</item 10>

<item 11>
Manchester United F.C.
The club holds the record for most top - division titles (20) -- including a record 13 Premier League titles -- and FA Community Shields (21). It was also the
first English club to win the European Cup in 1968, and, as of 2017, is the only British club to have won the Club World Cup, in 2008. United also became the
sole British club to win the Intercontinental Cup, in 1999. The club's most recent trophy came in May 2017, with the 2016 -- 17 UEFA Europa League.
</item 11>

<item 12>
Liverpool F.C.–Manchester United F.C. rivalry
Competition Manchester United wins Draws Liverpool wins League 67 46 55 FA Cup 9 League Cup 0 Europa League 0 Other Total 79 54 65
</item 12>

<item 13>
New England Patriots
The Patriots have appeared in the Super Bowl nine times in franchise history, the most of any team, seven of them since the arrival of head coach Bill Belichick
and quarterback Tom Brady in 2000. The Patriots have since become one of the most successful teams in NFL history, winning 14 AFC East titles in 16 seasons
since 2001, without a losing season in that period. The franchise has since set numerous notable records, including most wins in a ten - year period (126, in
2003 -- 2012), an undefeated 16 - game regular season in 2007, the longest winning streak consisting of regular season and playoff games in NFL history (a 21 -
game streak from October 2003 to October 2004), and the most consecutive division titles won by a team in NFL history (won eight straight division titles from
2009 to 2016). The team owns the record for most Super Bowls reached (seven) and won (five) by a head coach -- quarterback tandem. The Patriots are tied with
the 49ers and Cowboys for the second most Super Bowl wins with five. The Steelers are in front with six.
</item 13>

<item 14>
John Terry
Terry made his Chelsea debut on 28 October 1998 as a late substitute in a League Cup tie with Aston Villa; his first start came later that season in an FA Cup
third round match, a 2 -- 0 win over Oldham Athletic. He spent a brief period on loan with Nottingham Forest in 2000 to build up his first team experience and
was the subject of interest from both Forest manager David Platt and Huddersfield Town manager Steve Bruce.
</item 14>

<item 15>
FA Cup
Chasetown, whilst playing at Level 8 of English football during the 2007–08 competition, are the lowest-ranked team to play in the Third Round Proper (final 64,
of 731 teams entered that season). Chasetown was then a member of the Southern League Division One Midlands (a lower level within the Southern Football League),
when they lost to Football League Championship (Level 2) team Cardiff City, the eventual FA Cup runners-up that year. Their success earned the lowly
organisation over £60,000 in prize money.
</item 15>

<item 16>
List of Premier League players
The first player to reach the milestone was midfielder Gary Speed, in representation of Leeds United, Everton, Newcastle United and Bolton Wanderers; his 500th
match was Bolton's 4 -- 0 win over West Ham United on 9 December 2006. Speed held the record for most appearances until 14 February 2009, when goalkeeper David
James played his 536th match, for Portsmouth against his former team Manchester City. James ended with 572 appearances, a record which was broken by Ryan Giggs
on 14 May 2011, having played all of his matches for Manchester United. On 25 September 2017, Gareth Barry broke Giggs' record by playing his 633rd match, West
Bromwich Albion's 2 -- 0 loss at Arsenal.
</item 16>

<item 17>
History of Chelsea F.C.
The 1963 -- 72 seasons saw Chelsea regularly challenge for honours for the first time, although they often narrowly missed out. The League Cup was won in 1965,
the FA Cup in 1970 and the UEFA Cup Winners' Cup in 1971; they were also FA Cup runners - up in 1967 and League Cup runners - up in 1972. Several problems over
the next decade, principally the debt burden caused by an ambitious attempt to redevelop Stamford Bridge, brought the club to the brink of extinction, before a
revival under John Neal in the mid-1980s saw the club win the Second Division title and ultimately re-establish itself in the top flight.
</item 17>

<item 18>
England national football team
The motif of the England national football team has three lions passant guardant, the emblem of King Richard I, who reigned from 1189 to 1199. The lions, often
blue, have had minor changes to colour and appearance. Initially topped by a crown, this was removed in 1949 when the FA was given an official coat of arms by
the College of Arms; this introduced ten Tudor roses, one for each of the regional branches of the FA. Since 2003, England top their logo with a star to
recognise their World Cup win in 1966; this was first embroidered onto the left sleeve of the home kit, and a year later was moved to its current position,
first on the away shirt.
</item 18>

<item 19>
Newcastle United F.C.
The club found it difficult to adjust to the Second Division and were nearly further relegated in the 1937 -- 38 season, when they were spared on goal averages.
However, when World War II broke in 1939, Newcastle had a chance to regroup, and in the War period, they brought in Jackie Milburn, Tommy Walker and Bobby
Cowell. They were finally promoted back to the First Division at the end of the 1947 -- 48 season. During the 1950s, Newcastle won the FA Cup trophy on three
occasions within a five - year period, beating Blackpool in 1951, Arsenal in 1952, and Manchester City in 1955. However, after this last FA Cup victory the club
fell back into decline and were relegated to the Second Division once again at the end of the 1960 -- 61 season under the management of Charlie Mitten. Mitten
left after one season in the Second Division and was replaced by former player Joe Harvey. Newcastle returned to the First Division at the end of the 1964 -- 65
season after winning the Second Division title.
</item 19>

<item 20>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 20>

<item 21>
A.C. Milan
1968 -- 69, 1988 -- 89, 1989 -- 90, 1993 -- 94, 2002 -- 03, 2006 -- 07 UEFA Cup Winners' Cup 1967 -- 68, 1972 -- 73 UEFA Super Cup 5 1989, 1990, 1994, 2003,
2007 Worldwide Intercontinental Cup 1969, 1989, 1990 FIFA Club World Cup 2007
</item 21>

<item 22>
South Africa at the Rugby World Cup
South Africa have played at six of the eight Rugby World Cup tournaments, having been unable to compete in the first two tournaments due to a sports boycott
during the apartheid era. Following the end of apartheid, they hosted the 1995 Rugby World Cup and won the tournament, and were champions again at the 2007
tournament in France. With two tournament wins, they are one of the three best performing teams, along with Australia who have also won twice, and New Zealand
with three wins, the only team to do better.
</item 22>

<item 23>
Manchester United F.C. in European football
After their Champions League wins in 1999 and 2008, Manchester United also competed as UEFA's representatives at the 2000 FIFA Club World Championship and the
2008 FIFA Club World Cup. They were knocked out of the 2000 tournament at the group stage, but went on to win the 2008 competition, becoming the first English
side to do so.
</item 23>

<item 24>
Women's bowls in Australia
The first women's bowls match played in Australia took place in Stawell, Victoria in October 1881. The first women's only bowls club was not created for another
seventeen years, when the Rainsford Bowls Club was created on 16 December 1898 at the home of J. Rainsford Needham, who lived in Glenferrie, Victoria. The first
women's bowls association was created in September 1907. The association was called the Victorian Ladies' Bowling Association, and was created by six Melbourne,
Victoria based clubs. It was the first women's bowling association created the world.
</item 24>

<item 25>
American football
American football Larry Fitzgerald (in blue) catches a pass while Cortland Finnegan (in red) plays defense at the 2009 Pro Bowl. Highest governing body IFAF
Nicknames Football gridiron First played November 6, 1869 New Brunswick, New Jersey, United States (Princeton vs. Rutgers) Characteristics Contact Full -
contact Team members 11 (both teams may freely substitute players between downs) Type Team sport ball game Equipment Football (leather prolate spheroid)
Football helmet Pads (shoulder and knee) Venue Football field (rectangular: 120 yards long, 53 1 / 3 yards wide) Glossary Glossary of American football Presence
Country or region Worldwide (most prominent in North America, Europe, and Japan) Olympic No (demonstrated at the 1932 Summer Olympics) World Games Yes
(invitational sport at 2005 and 2017 Games).
</item 25>

<item 26>
Sam Fletcher (soccer)
Sam Fletcher (1890 in Manchester, England – 22 January 1972 in Cranston, Rhode Island) was an English football (soccer) full back who played professionally in
England, Canada and the United States. He later coached the Brown University soccer team.
</item 26>

<item 27>
Cleveland Browns
Since resuming operations in 1999, the Browns have struggled to find success. They have had only two winning seasons (in 2002 and 2007), one playoff appearance
(2002), and no playoff wins. The franchise has also been noted for a lack of stability with quarterbacks, having started 28 players in the position since 1999.
Through the end of the 2017 season, the Browns' win -- loss record since returning to the NFL in 1999 is 88 -- 216. In 2017, the Browns became only the second
team in league history to finish a season with an 0 -- 16 record, joining the 2008 Detroit Lions, and after the Buffalo Bills broke their 17 - year playoff
drought in 2017, the Browns now also hold the longest active playoff drought in the NFL, at 15 seasons.
</item 27>

<item 28>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 28>

<item 29>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 29>

<item 30>
Premier League records and statistics
Most points in a season: 95, Chelsea (2004 -- 05) Fewest points in a season: 11, Derby County (2007 -- 08) Most points in a season without winning the league:
89, Manchester United (2011 -- 12) Fewest points in a season while winning the league: 75, Manchester United (1996 -- 97) Most points in a season while being
relegated: 42 games: 49, Crystal Palace (1992 -- 93) 38 games: 42, West Ham United (2002 -- 03) Fewest points in a season while surviving relegation: 34, West
Bromwich Albion (2004 -- 05)
</item 30>

<item 31>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 31>

<item 32>
East Germany–West Germany football rivalry
On national team level West Germany played its first post-war international on 22 November 1950 against Switzerland in Stuttgart, while East Germany played
their first game against Poland on 21 September 1952 in Warsaw and its 293rd and last on 12 September 1990 against Belgium in Brussels. The two sides met just
once on senior national team level, on 22 June 1974, in a group game of the 1974 FIFA World Cup, held in West Germany. The game in Hamburg, in front of 62,000,
was won 1 -- 0 by the guest team courtesy to a goal by Jürgen Sparwasser. East Germany finished the tournament in sixth place while West Germany won the FIFA
World Cup. For the East it was the only participation while the West won the 1954 and 1990 editions as well. The two countries never met again at this level
despite West Germany frequently requesting a rematch but the East declining, despite strong interest from East German players, coaches and fans.
</item 32>

<item 33>
List of winless seasons
A winless season is a regular season in which a sports team fails to win any of their games. The antithesis of a perfect season, this ignominy has been suffered
twelve times in professional American football, six times in arena football, three times in professional Canadian football, once each in American professional
lacrosse and box lacrosse, more than twenty - five times in major Australian football leagues, thirteen times in top - level rugby league, at least twice in top
- level rugby union, and twice in English county cricket.
</item 33>

<item 34>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 34>

<item 35>
Arthur James (footballer)
Arthur James (January 1855 – June 1911) was an English footballer who played as an outside right for Small Heath Alliance, later to become Birmingham City, from
the foundation of the club in 1875 until his career was ended by injury in 1887.
</item 35>

<item 36>
West Ham United F.C.
Premier League: Home: 6 -- 0 v Barnsley 10 January 1998 Away: 5 -- 0 v Derby County 10 November 2007
</item 36>

<item 37>
2016 FIFA Club World Cup
The 2016 FIFA Club World Cup (officially known as the FIFA Club World Cup Japan 2016 presented by Alibaba YunOS Auto for sponsorship reasons) was the 13th
edition of the FIFA Club World Cup, a FIFA - organised international club football tournament between the champion clubs from each of the six continental
confederations, as well as the national league champion from the host country. The tournament was hosted by Japan. Real Madrid won their second Club World Cup,
defeating hosts Kashima Antlers in the final.
</item 37>

<item 38>
History of Arsenal F.C. (1966–present)
The 2016 / 17 season was one of Arsenal's most testing for competitions in Europe, having taken a race with Liverpool and Manchester City to the final day of
the season. Despite winning 3 - 1 against Everton, results elsewhere meant they only finished fifth, missing out on a Champions League spot for the first time
in two decades. However Arsenal won the FA Cup Final 2 - 1 against Chelsea. This was their third win in four seasons and made them the most successful club in
the history of the competition.
</item 38>

<item 39>
Atlanta Braves
From 1991 to 2005, the Braves were one of the most successful teams in baseball, winning division titles an unprecedented 14 consecutive times (omitting the
strike - shortened 1994 season in which there were no official division champions), and producing the greatest pitching rotation in the history of baseball. The
Braves won the NL West 1991 -- 93 and the NL East 1995 -- 2005, and they returned to the playoffs as the National League Wild Card in 2010. The Braves advanced
to the World Series five times in the 1990s, winning the title in 1995. Since their debut in the National League in 1876, the franchise has won 17 divisional
titles, 17 National League pennants, and three World Series championships -- in 1914 as the Boston Braves, in 1957 as the Milwaukee Braves, and in 1995 in
Atlanta. The Braves are the only Major League Baseball franchise to have won the World Series in three different home cities.
</item 39>

<item 40>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won nine World Series championships, tied for the third-most of any MLB team, and they have
played in 13. Their most recent appearance and win was in . In addition, they won the American League pennant, but were not able to defend their 1903 World
Series championship when the New York Giants refused to participate in the 1904 World Series. Founded in as one of the American League's eight charter
franchises, the Red Sox' home ballpark has been Fenway Park since . The "Red Sox" name was chosen by the team owner, John I. Taylor, "circa" 1908, following the
lead of previous teams that had been known as the "Boston Red Stockings", including the forerunner of the Atlanta Braves.
</item 40>

<item 41>
1914 FA Cup Final
The 1914 FA Cup Final was a football match between Burnley and Liverpool on 25 April 1914 at Crystal Palace, London. It was the final match of the 1913–14 FA
Cup, the 43rd season of the country's primary cup competition, the Football Association Challenge Cup, better known as the FA Cup. Both teams were appearing in
their first final.
</item 41>

<item 42>
List of Juventus F.C. records and statistics
Italy's most successful club of the 20th century and the most successful club in the history of Italian football, Juventus have won the Italian League
Championship, the country's premier football club competition and organised by Lega Nazionale Professionisti Serie A (LNPA), a record 34 times and have the
record of consecutive triumphs in that tournament (seven, between 2011 -- 12 and 2017 -- 18). They have also won the Coppa Italia, the country's primary cup
competition, a record 13 times, becoming the first team to retain the trophy successfully with their triumph in the 1959 -- 60 season, and the first to win it
in three consecutive seasons from the 2014 -- 15 season to the 2016 -- 17 season, and went on to win it a fourth consecutive time in 2017 -- 18. In addition,
the club holds the joint record with Milan for Supercoppa Italiana wins with seven, the most recent coming in 2015.
</item 42>

<item 43>
FIFA World Cup
FIFA World Cup Founded 1930; 88 years ago (1930) Region International (FIFA) Number of teams 32 (finals) 211 (eligible to enter qualification) Related
competitions FIFA Confederations Cup Current champions France (2nd title) Most successful team (s) Brazil (5 titles) Television broadcasters List of
broadcasters Website fifa.com/worldcup/
</item 43>

<item 44>
Everton F.C.
Formed in 1878, Everton were founding members of The Football League in 1888 and won their first league championship two seasons later. Following four league
titles and two FA Cup wins, Everton experienced a lull in the immediate post World War Two period until a revival in the 1960s which saw the club win two league
championships and an FA Cup. The mid-1980s represented their most recent period of sustained success, with two League Championship successes, an FA Cup, and the
1985 European Cup Winners' Cup. The club's most recent major trophy was the 1995 FA Cup. The club's supporters are known as Evertonians.
</item 44>

<item 45>
History of Indian football
Football was introduced to India by British soldiers in the mid-nineteenth century. It spread because of the efforts of Nagendra Prasad Sarbadhikari. In 1888
the Durand Cup was founded by then India's Foreign Secretary, Mortimer Durand at Simla, India. The Durand Cup is the third oldest football competition behind
the FA Cup and the Scottish Cup. It was initiated, as a recreation for British troops stationed in India. Royal Scots Fusiliers won the first edition of the cup
by beating Highland Light Infantry 2 -- 1 in the Final. In 1893 the IFA Shield was founded as the fourth oldest trophy in the world. Calcutta, then capital of
British India, soon became the hub of Indian football. Sarada FC was the oldest Indian football club.
</item 45>

<item 46>
Stan Fairbairn
Stan Fairbairn (14 July 1886 – 26 February 1943) was an Australian rules footballer who played with Melbourne in the Victorian Football League (VFL).
</item 46>

<item 47>
Nottingham Forest F.C.
Forest were founder members of the Football Alliance in 1889 before joining the Football League in 1892. They have since mostly competed in the top two League
tiers except five seasons in the third tier. Forest won the FA Cup in 1898 and 1959. Their most successful period was in the management reign of Brian Clough
and Peter Taylor between 1976 and 1982. With Forest they won the 1977 -- 78 Football League title followed by the 1979 and 1980 European Cups. They also won two
Football League Cups at Forest together. After Taylor left Clough won two more League Cups and two Full Members Cups.
</item 47>

<item 48>
A.C. Milan
A.C. Milan honours Type Competition Titles Seasons / Years Domestic Serie A 18 1901, 1906, 1907, 1950 -- 51, 1954 -- 55, 1956 -- 57, 1958 -- 59, 1961 -- 62,
1967 -- 68, 1978 -- 79, 1987 -- 88, 1991 -- 92, 1992 -- 93, 1993 -- 94, 1995 -- 96, 1998 -- 99, 2003 -- 04, 2010 -- 11 Serie B 1980 -- 81, 1982 -- 83 Coppa
Italia 5 1966 -- 67, 1971 -- 72, 1972 -- 73, 1976 -- 77, 2002 -- 03 Supercoppa Italiana 7 1988, 1992, 1993, 1994, 2004, 2011, 2016 Continent European Cup / UEFA
Champions League 7 1962 -- 63, 1968 -- 69,
</item 48>

<item 49>
Gareth Southgate
He won the League Cup with both Aston Villa and Middlesbrough (in 1995 -- 96 and 2003 -- 04 respectively), and captained Crystal Palace to win the First
Division championship in 1993 -- 94. He also played in the 2000 FA Cup Final for Villa and the 2006 UEFA Cup Final for Middlesbrough. Internationally, Southgate
made 57 appearances for the England national team between 1995 and 2004, featuring in the 1998 FIFA World Cup and both the 1996 and 2000 European Championships.
His playing career ended in May 2006 at the age of 35, and after more than 500 league appearances.
</item 49>

<item 50>
1864 Open Championship
The 1864 Open Championship was the fifth Open Championship and was held on 16 September at Prestwick Golf Club. Tom Morris, Sr. won the championship for the
third time, by two shots from Andrew Strath. There were sixteen competitors.
</item 50>

<item 51>
1959 FA Cup Final
1959 FA Cup Final Event 1958 -- 59 FA Cup Nottingham Forest Luton Town Date 2 May 1959 Venue Wembley Stadium, London Referee Jack Clough (Bolton) Attendance
100,000 ← 1958 1960 →
</item 51>

<item 52>
1931 FA Cup Final
The 1931 FA Cup Final was a football match between West Bromwich Albion and Birmingham, played on 25 April 1931 at the original Wembley Stadium in London. The
showpiece event was the final match of the 1930–31 staging of English football's primary cup competition, the Football Association Challenge Cup (better known
as the FA Cup). The match was the 56th FA Cup Final, the ninth to be played at Wembley.
</item 52>

<item 53>
2015–16 Leicester City F.C. season
Games played 43 (38 Premier League) (2 FA Cup) (3 League Cup) Games won 25 (23 Premier League) (0 FA Cup) (2 League Cup) Games drawn 12 (12 Premier League) (1
FA Cup) (1 League Cup) Games lost 4 (3 Premier League) (1 FA Cup) Goals scored 76 (67 Premier League) (2 FA Cup) (7 League Cup) Goals conceded 42 (35 Premier
League) (4 FA Cup) (3 League Cup) Goal difference + 34 (+ 32 Premier League) (- 2 FA Cup) (+ 4 League Cup) Clean sheets 14 (14 Premier League) Most appearances
42 Appearances (Marc Albrighton) Top scorer 24 Goals (Jamie Vardy) Winning Percentage Overall: 21 / 36 (58.33%)
</item 53>

<item 54>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 54>

<item 55>
1998 FIFA World Cup
The tournament was won by host country France, who beat defending champions Brazil 3 -- 0 in the final. France won their first title, becoming the seventh
nation to win a World Cup, and the sixth (after Uruguay, Italy, England, West Germany and Argentina) to win the tournament on home soil. Croatia, Jamaica, Japan
and South Africa made their first appearances in the finals.
</item 55>

<item 56>
1951 FA Cup Final
The 1951 FA Cup Final was contested by Newcastle United and Blackpool at Wembley on 28 April 1951. Newcastle won 2–0, with both goals scored by Jackie Milburn.
</item 56>

<item 57>
Army–Navy Game
Army -- Navy Game Army Black Knights Navy Midshipmen Sport College football First meeting November 29, 1890 Latest meeting December 9, 2017 Next meeting
December 8, 2018 Statistics Meetings total 118 All - time record Navy leads 60 -- 51 -- 7 Longest win streak Navy, 14 (2002 -- 2015) Current win streak Army, 2
(2016 -- present)
</item 57>

<item 58>
Winston Foster
Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three
seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961
Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept
his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before
making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent
one season as Bromsgrove's assistant manager.
</item 58>

<item 59>
Second City derby
815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final
27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
</item 59>

<item 60>
Premier League
Premier League Founded 20 February 1992 Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number of teams 20 Level on pyramid
Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA Champions League UEFA Europa League
Current champions Chelsea (5th title) (2016 -- 17) Most championships Manchester United (13 titles) TV partners Sky Sports and BT Sport (live matches) Sky
Sports and BBC (highlights) Website premierleague.com 2017 -- 18 Premier League
</item 60>

<item 61>
FA Cup
ITV lost the rights to the FA Cup beginning with the 2014 -- 15 FA Cup, terrestrial rights will return to BBC Sport, with the final being shown on BBC One while
BT Sport hold the pay TV rights. Under this deal, the BBC will show around the same number of games as ITV and still having the first pick for each round.
</item 61>

<item 62>
United States men's national soccer team
The United States men's national soccer team is controlled by the United States Soccer Federation and competes in the Confederation of North, Central American
and Caribbean Association Football. The team has appeared in ten FIFA World Cups, including the first in 1930, where they reached the semi-finals. The U.S.
participated in the 1934 and 1950 World Cups, winning 1 -- 0 against England in the latter. After 1950, the U.S. did not qualify for the World Cup until 1990.
The U.S. hosted the 1994 World Cup, where they lost to Brazil in the round of sixteen. They qualified for five more consecutive World Cups after 1990 (for a
total of seven straight appearances, a feat shared with only seven other nations), becoming one of the tournament's regular competitors and often advancing to
the knockout stage. The U.S. reached the quarter - finals of the 2002 World Cup, where they lost to Germany.
</item 62>

<item 63>
Manchester City F.C.
The club's most successful period was in the late 1960s and early 1970s, when they won the League Championship, FA Cup, League Cup and European Cup Winners' Cup
under the management team of Joe Mercer and Malcolm Allison. After losing the 1981 FA Cup Final, the club went through a period of decline, culminating in
relegation to the third tier of English football for the only time in their history in 1998. Having regained their Premier League status in the early 2000s, the
club was purchased in 2008 by Abu Dhabi United Group and has since become one of the wealthiest in the world. Since 2011, the club have won five major honours,
including the Premier League in 2012 and 2014.
</item 63>

<item 64>
Currie Cup
The Currie Cup is one of the oldest rugby competitions, with the first games played in 1889 but it was only in 1892 that it became officially known as the
Currie Cup. The competition had its humble beginnings as an inter-province competition in 1884, but when the South African Rugby Board was founded in 1889 it
decided to organize a national competition that would involve representative teams from all the major unions. The original participating unions were Western
Province, Griqualand West, Transvaal and Eastern Province. The first tournament was held in Kimberley and was won by Western Province. For a prize they received
a silver cup donated by the South African Rugby Board, now displayed at the SA Rugby Museum in Cape Town. The story of how the Currie Cup came to be comes from
the first overseas rugby team to tour South Africa in 1891, The British Isles, who carried with them a particularly precious bit of cargo. Among the bags, boots
and balls was a golden cup given to them by Sir Donald Currie, owner of Union - Castle Lines, the shipping company that transported them to the southern tip of
Africa.
</item 64>

<item 65>
UConn Huskies women's basketball
UConn owns the two longest winning streaks, any gender, in college basketball history. The longest streak, 111 straight wins, started with a win against
Creighton on November 23, 2014, and ended on March 31, 2017 when a buzzer - beater at the end of the overtime caused a loss in the 2017 NCAA Final Four by
Mississippi State. The second streak counts 90 consecutive wins, including two undefeated seasons (2008 -- 09 and 2009 -- 10), and was delimited by two losses
against Stanford, the first on April 6, 2008 in the National Semifinals of the NCAA Tournament, and the second -- three seasons later -- on December 19, 2010.
</item 65>

<item 66>
Currie Cup
Sir Donald was clear with his instructions -- hand this trophy over to the team in South Africa that gives you the best game; and after a spirited display where
the unbeaten British Lions narrowly won 3 - 0, Griqualand West became the first ever holders of the Currie Cup. They then handed the trophy over to the South
African rugby board and it became the floating trophy for the Currie Cup competition. The inaugural Currie Cup tournament was thus held in 1892 with Western
Province earning the honour of holding it aloft as the first official winners.
</item 66>

<item 67>
Fyansford, Victoria
Fyansford is a township on the western edge of Geelong, Victoria, Australia, named after Captain Foster Fyans who came to Geelong as a Police magistrate in
October, 1837. It is located at the junction of the Barwon and Moorabool rivers.
</item 67>

<item 68>
FA Cup
The FA Cup winners qualify for the following season's UEFA Europa League (formerly named the UEFA Cup; until 1998 they entered the Cup Winners' Cup instead).
This European place applies even if the team is relegated or is not in the English top flight. In the past, if the FA Cup winning team also qualified for the
following season's Champions League or Europa League through their league position, then the losing FA Cup finalist was given the Europa League place instead.
FA Cup winners enter the Europa League at the group stage. Losing finalists, if they entered the Europa League, began earlier, at the play-off or third
qualifying round stage. From the 2015–16 UEFA Europa League season, however, UEFA will not allow the runners-up to qualify for the Europa League through the
competition.
</item 68>

<item 69>
Newcastle United F.C.
The club has been a member of the Premier League for all but three years of the competition's history, spending 85 seasons in the top tier as of May 2016, and
has never dropped below English football's second tier since joining the Football League in 1893. They have won four League Championship titles, six FA Cups and
a Charity Shield, as well as the 1969 Inter-Cities Fairs Cup and the 2006 UEFA Intertoto Cup. Newcastle United has the ninth highest total of trophies won by an
English club. The club's most successful period was between 1904 and 1910, when they won an FA Cup and three of their First Division titles. The club were
highly successful in the Premier League in the 1990s and early 2000s without winning any trophies, but have been mostly struggling since the 2006 -- 07 season,
and were relegated in 2009 and 2016. They returned to the Premiership for the 2017 -- 18 season after winning the Championship title the preceding year.
</item 69>

<item 70>
Manchester United F.C.
Following an eighth-place finish in the 1969–70 season and a poor start to the 1970–71 season, Busby was persuaded to temporarily resume managerial duties, and
McGuinness returned to his position as reserve team coach. In June 1971, Frank O'Farrell was appointed as manager, but lasted less than 18 months before being
replaced by Tommy Docherty in December 1972. Docherty saved Manchester United from relegation that season, only to see them relegated in 1974; by that time the
trio of Best, Law, and Charlton had left the club. The team won promotion at the first attempt and reached the FA Cup final in 1976, but were beaten by
Southampton. They reached the final again in 1977, beating Liverpool 2–1. Docherty was dismissed shortly afterwards, following the revelation of his affair with
the club physiotherapist's wife.Dave Sexton replaced Docherty as manager in the summer of 1977.
</item 70>

<item 71>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26 wins. The second - longest winning streak is 22 by the 2017
Cleveland Indians, which is still ongoing and the American League record. The Chicago Cubs franchise has won 21 games twice, once in 1880 when they were the
Chicago White Stockings and once in 1935.
</item 71>

<item 72>
Everton F.C.
Current manager, Roberto Martínez, is the fourteenth permanent holder of the position since it was established in 1939. There have also been four caretaker
managers, and before 1939 the team was selected by either the club secretary or by committee. The club's longest-serving manager has been Harry Catterick, who
was in charge of the team from 1961–73, taking in 594 first team matches. The Everton manager to win most domestic and international trophies is Howard Kendall,
who won two Division One championships, the 1984 FA Cup, the 1984 UEFA Cup Winners' Cup, and three Charity Shields.
</item 72>

<item 73>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 73>

<item 74>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 74>

<item 75>
Fed Cup
Fed Cup is the premier international team competition in women's tennis, launched in 1963 to celebrate the 50th anniversary of the International Tennis
Federation (ITF). The competition was known as the Federation Cup until 1995. The Fed Cup is the world's largest annual women's international team sports
competition in terms of the number of nations that compete. The current Fed Cup Chairperson is Katrina Adams.
</item 75>

<item 76>
Everton F.C.
The club also owned and operated a professional basketball team, by the name of Everton Tigers, who compete in the elite British Basketball League. The team was
launched in the summer of 2007 as part of the clubs' Community programme, and play their home games at the Greenbank Sports Academy. The team was an amalgam of
the Toxteth Tigers community youth programme which started in 1968. The team quickly became one of the most successful in the league winning the BBL Cup in 2009
and the play-offs in 2010. However Everton withdrew funding before the 2010–11 season and the team was re launched as the Mersey Tigers.
</item 76>

<item 77>
2005 FA Cup Final
The 2005 FA Cup Final was a football match played between Arsenal and Manchester United on 21 May 2005 at the Millennium Stadium, Cardiff. It was the final
match of the 2004 -- 05 FA Cup, the 124th season of English football's primary cup competition, the FA Cup. Arsenal became the first team to win the FA Cup via
a penalty shoot - out, despite being outplayed throughout the game, after neither side managed to score in the initial 90 minutes or in 30 minutes of extra
time. The shoot - out finished 5 -- 4 to Arsenal, with Patrick Vieira scoring the winning penalty after Paul Scholes' shot was saved by Arsenal goalkeeper Jens
Lehmann.
</item 77>

<item 78>
Gambia women's national football team
The Gambia Women's National Football Team represents the Gambia in international football competition. The team, however, has not competed in a match recognised
by FIFA, the sport's international governing body, despite that organised women's football has been played in the country since 1998. The Gambia has two youth
teams, an under-17 side that has competed in FIFA U-17 Women's World Cup qualifiers, and an under-19 side that withdrew from regional qualifiers for an under-19
World Cup. The development of a national team faces challenges similar to those across Africa, although the national football association has four staff members
focusing on women's football.
</item 78>

<item 79>
Ray Snowball
Raymond Snowball (born 10 March 1932) is an English former amateur footballer who played as a goalkeeper in the Football League for Darlington. He is better
known for his achievements while playing for Crook Town, with whom he won three FA Amateur Cups, in 1959, 1962 and 1964.
</item 79>

<item 80>
Super Bowl XIV
Super Bowl XIV was an American football game between the National Football Conference (NFC) champion Los Angeles Rams and the American Football Conference (AFC)
champion Pittsburgh Steelers to decide the National Football League (NFL) champion for the 1979 season. The Steelers defeated the Rams by the score of 31–19,
becoming the first team to win four Super Bowls. The game was played on January 20, 1980, at the Rose Bowl in Pasadena, California, and was attended by a Super
Bowl record 103,985 spectators. This also became the first Super Bowl where the game was coincidentally played in the home market of one of the participants, as
Pasadena is about northeast of Downtown Los Angeles. It was the last time the Rams made the Super Bowl while based in Los Angeles until LIII in 2018.
</item 80>

<item 81>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 81>

<item 82>
Liverpool F.C.
Liverpool Football Club is a professional football club in Liverpool, England, that competes in the Premier League, the top tier of English football. The club
has won 5 European Cups, more than any other English club, 3 UEFA Cups, 3 UEFA Super Cups, 18 League titles, 7 FA Cups, 8 League Cups, and 15 FA Community
Shields.
</item 82>

<item 83>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 83>

<item 84>
List of FIFA World Cup finals
The FIFA World Cup is an international association football competition established in 1930. It is contested by the men's national teams of the members of
Fédération Internationale de Football Association (FIFA), the sport's global governing body. The tournament has taken place every four years, except in 1942 and
1946, when the competition was cancelled due to World War II. The most recent World Cup, hosted by Brazil in 2014, was won by Germany, who beat Argentina 1 -- 0
after extra time.
</item 84>

<item 85>
Singapore FA Cup
After the Singapore Cup and League Cup, the Singapore FA Cup is the next major cup competition in Singapore. For a number of years, the FA Cup was solely
restricted to NFL Clubs. In 2006, S.League clubs were once again allowed in the competition, but were only permitted to field their developmental Prime League
teams. The team matchups were drawn out of a hat against one another for the initial 2006 and 2007 seasons before being seeded into two groups after 2008.
</item 85>

<item 86>
1976 FA Cup Final
United had finished third in the First Division that season, and were strong favourites, while unfancied Southampton had finished sixth in the Second Division.
In one of the biggest shocks in the history of the final, Southampton won 1 -- 0 through an 83rd - minute goal from Bobby Stokes. It was the first time
Southampton won a major trophy.
</item 86>

<item 87>
Premier League
Premier League Founded 20 February 1992; 26 years ago (1992 - 02 - 20) Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number
of teams 20 Level on pyramid Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA
Champions League UEFA Europa League Current champions Manchester City (3rd title) (2017 -- 18) Most championships Manchester United (13 titles) Most appearances
Gareth Barry (653) Top goalscorer Alan Shearer (260 goals) TV partners Sky Sports and BT Sport (live matches) Sky Sports and BBC (highlights) Website
premierleague.com 2018 -- 19 Premier League
</item 87>

<item 88>
1922 World Series
In the 1922 World Series, the New York Giants defeated the New York Yankees in five games (four games to none with one tie; starting this year the World Series
was again best-of-seven). By now, the term "World Series" was being used frequently, as opposed to "World's Series". As with the 1921 World Series, every game
was played at the Polo Grounds because it housed both teams, with the home team alternating; it was also the Yankees' final season at the Polo Grounds, as they
would move into the then-under construction Yankee Stadium for the 1923 season, which ended in them winning the rematch.
</item 88>

<item 89>
Dolphins–Patriots rivalry
No. Date Location Winning team Losing team Score Series Attendance October 4, 2010 Sun Life Stadium Patriots Patriots 41 -- 14 Patriots 1 -- 0 69,090 January 2,
2011 Gillette Stadium Patriots Dolphins 38 -- 7 Patriots 2 -- 0 68,756 September 12, 2011 Sun Life Stadium Patriots Dolphins 38 -- 24 Patriots 3 -- 0 66,860
December 24, 2011 Gillette Stadium Patriots Dolphins 27 -- 24 Patriots 4 -- 0 68,756 5 December 2, 2012 Sun Life Stadium Patriots Dolphins 23 -- 16 Patriots 5
-- 0 72,114 6 December 30, 2012 Gillette Stadium Patriots Dolphins 28 -- 0 Patriots 6 -- 0 68,736 7 October 27, 2013 Gillette Stadium Patriots Dolphins 27 -- 17
Patriots 7 -- 0 68,736 8 December 15, 2013 Sun Life Stadium Dolphins Patriots 24 -- 20 Patriots 7 -- 1 71,863 9 September 7,
</item 89>

<item 90>
1936 FA Cup Final
The 1936 FA Cup Final was a football match between Arsenal and Sheffield United on 25 April 1936 at Wembley. The showpiece match of English football's primary
cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the 61st Cup final, and the fourteenth at the national stadium.
</item 90>

<item 91>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 91>

<item 92>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 92>

<item 93>
2017–18 FA Cup
The draw for the quarter - finals took place on 17 February 2018 at 20: 00 GMT and was broadcast live on BT Sport, the BBC Sport website and app, and BBC Radio
5 Live. This round included one team from Level 3 still in the competition, Wigan Athletic, who were the lowest - ranked team in this round.
</item 93>

<item 94>
1983 America's Cup
The 1983 America's Cup was the occasion of the first winning challenge to the New York Yacht Club, which had successfully defended the cup over a period of 132
years. An Australian syndicate representing the Royal Perth Yacht Club fielded the Australia II, skippered by John Bertrand, against defender Liberty, skippered
by Dennis Conner. Australia II won the match races to win the America's Cup, ending the longest winning streak in sporting history and ending U.S. domination of
the racing series.
</item 94>

<item 95>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 95>

<item 96>
Longest NCAA Division I football winning streaks
In American college football the longest NCAA Division I winning streak is held by the University of Oklahoma Sooners, who won 47 consecutive games between 1953
and 1957. The longest FCS winning streak is held by the North Dakota State Bison who won 33 consecutive games between 2012 and 2014.
</item 96>

<item 97>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 97>

<item 98>
Liverpool F.C.
Liverpool's first trophy was the Lancashire League, which it won in the club's first season. In 1901, the club won its first League title, while its first
success in the FA Cup was in 1965. In terms of the number of trophies won, Liverpool's most successful decade was the 1980s, when the club won six League
titles, two FA Cups, four League Cups, five Charity Shields (one shared) and two European Cups.
</item 98>

<item 99>
History of Everton F.C.
Everton Football Club have a long and detailed history. The club's roots loosely lie with a Methodist New Connexion congregation who had a chapel on the corner
of Breckfield Road North and St. Domingo Vale in Everton, Liverpool. Initially formed as St. Domingo FC, named after the location of the chapel, the football
team was renamed Everton in 1878 after the district of Everton. Since then Everton have had a successful history winning the Cup Winners' Cup, the league title
nine times and the FA Cup five times. They are the only club to have played over 100 seasons in the top flight of English football, the 2014 -- 15 season being
their 112th.
</item 99>

<item 100>
Wales at the FIFA World Cup
The FIFA World Cup is an international association football competition contested by the men's national teams of the members of Fédération Internationale de
Football Association (FIFA), the sport's global governing body. The championship has been contested every four years since the first tournament in 1930, except
in 1942 and 1946, due to World War II. The Wales national football team has entered every World Cup since the 1950 tournament, but to date has only qualified
for one World Cup, in 1958. On that occasion, they reached the quarter - finals before being eliminated by eventual winners Brazil.
</item 100>
=== END ITEM id=0d5bc583af3f88a0 ===
