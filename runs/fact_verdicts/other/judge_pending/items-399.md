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

=== ITEM id=c0c75083e2601027 ===
Gold sentences and facts:
Sentence 0: ESPN Monday Night Football ( abbreviated as MNF and also known as ESPN Monday Night Football on ABC for rare live special broadcast ) is a live television broadcast of weekly National Football League ( NFL ) games on ESPN in the United States . From 1970 to 2005 , it aired on sister broadcast network ABC . Monday Night Football was , along with Hallmark Hall of Fame and the Walt Disney anthology television series , one of the longest - running prime time programs ever on commercial network television , and one of the highest - rated , particularly among male viewers . MNF is preceded on air by Monday Night Countdown served by Applebee 's .
  Fact 0.0: ESPN Monday Night Football is abbreviated as MNF.
  Fact 0.1: ESPN Monday Night Football is also known as ESPN Monday Night Football on ABC for rare live special broadcast.
  Fact 0.2: ESPN Monday Night Football is a live television broadcast of weekly National Football League (NFL) games.
  Fact 0.3: ESPN Monday Night Football airs on ESPN in the United States.
  Fact 0.4: From 1970 to 2005, Monday Night Football aired on sister broadcast network ABC.
  Fact 0.5: Monday Night Football is one of the longest-running prime time programs ever on commercial network television.
  Fact 0.6: Monday Night Football is, along with Hallmark Hall of Fame and the Walt Disney anthology television series, one of the longest-running prime time programs ever on commercial network television.
  Fact 0.7: Monday Night Football is one of the highest-rated programs, particularly among male viewers.
  Fact 0.8: Monday Night Football is preceded on air by Monday Night Countdown.
  Fact 0.9: Monday Night Countdown is served by Applebee's.
Sentence 1: ESPN Monday Night Football Genre NFL game telecasts Created by Roone Arledge Directed by Chet Forte ( 1970 -- 1986 ) Larry Kamm ( 1987 ) Craig Janoff ( 1988 -- 1999 ) Drew Esocoff ( 2000 -- 2005 ) Chip Dean ( 2006 -- present ) Presented by Commentators : Sean McDonough Lisa Salters Studio hosts : Suzy Kolber Steve Young Randy Moss Matt Hasselbeck Charles Woodson Opening theme `` Score '' by Bob 's Band ( 1970 -- 1975 ) `` All My Rowdy Friends Are Here on Monday Night '' by Hank Williams , Jr. ( 1989 -- 2011 ; 2017 -- present ) `` Heavy Action '' by Johnny Pearson ( 1976 -- 1988 ; 2011 -- 2016 ) ( used as secondary theme from 1989 to 2011 and again from 2017 -- present ) Country of origin United States Original language ( s ) English No. of seasons 47 ( NFL seasons ) No. of episodes 718 ( games ) Production Executive producer ( s ) Norby Williamson ( 2006 -- present ) Producer ( s ) Roger Lewin Jay Rothman Suzy Kolber ( uncredited ; 2006 -- present ) Location ( s ) Various NFL stadiums ( game telecasts ) ESPN Center , Bristol , Connecticut ( studio segments ) Camera setup Multi-camera Running time 3 - 4 hours Production company ( s ) National Football League ABC Sports ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Release Original network ABC ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Picture format 480i ( SDTV ) ( 1970 -- 2010 ) , 480i ( 16 : 9 SDTV ) ( 2011 -- present ) , 720p ( HDTV ) ( 2011 -- present ) Original release September 21 , 1970 ( 1970 - 09 - 21 ) -- present Chronology Related shows Monday Night Countdown External links Website espn.go.com/nfl/mnf
  Fact 1.0: ESPN Monday Night Football has the genre NFL game telecasts.
  Fact 1.1: ESPN Monday Night Football was created by Roone Arledge.
  Fact 1.2: Chet Forte directed ESPN Monday Night Football from 1970 to 1986.
  Fact 1.3: Larry Kamm directed ESPN Monday Night Football in 1987.
  Fact 1.4: Craig Janoff directed ESPN Monday Night Football from 1988 to 1999.
  Fact 1.5: Drew Esocoff directed ESPN Monday Night Football from 2000 to 2005.
  Fact 1.6: Chip Dean has directed ESPN Monday Night Football from 2006 to the present.
  Fact 1.7: The commentators of ESPN Monday Night Football are Sean McDonough and Lisa Salters.
  Fact 1.8: The studio hosts of ESPN Monday Night Football are Suzy Kolber, Steve Young, Randy Moss, Matt Hasselbeck and Charles Woodson.
  Fact 1.9: The opening theme 'Score' by Bob's Band was used from 1970 to 1975.
  Fact 1.10: The opening theme 'All My Rowdy Friends Are Here on Monday Night' by Hank Williams, Jr. was used from 1989 to 2011 and again from 2017 to the present.
  Fact 1.11: The opening theme 'Heavy Action' by Johnny Pearson was used from 1976 to 1988 and from 2011 to 2016.
  Fact 1.12: 'Heavy Action' was used as the secondary theme from 1989 to 2011 and again from 2017 to the present.
  Fact 1.13: The country of origin of ESPN Monday Night Football is the United States.
  Fact 1.14: The original language of ESPN Monday Night Football is English.
  Fact 1.15: ESPN Monday Night Football has had 47 NFL seasons.
  Fact 1.16: ESPN Monday Night Football has had 718 games as episodes.
  Fact 1.17: Norby Williamson has been executive producer of ESPN Monday Night Football from 2006 to the present.
  Fact 1.18: Roger Lewin and Jay Rothman were producers of ESPN Monday Night Football.
  Fact 1.19: Suzy Kolber is an uncredited producer of ESPN Monday Night Football from 2006 to the present.
  Fact 1.20: ESPN Monday Night Football game telecasts are located at various NFL stadiums.
  Fact 1.21: ESPN Monday Night Football studio segments are produced at ESPN Center in Bristol, Connecticut.
  Fact 1.22: ESPN Monday Night Football uses a multi-camera setup.
  Fact 1.23: ESPN Monday Night Football has a running time of 3 to 4 hours.
  Fact 1.24: The National Football League is a production company of ESPN Monday Night Football.
  Fact 1.25: ABC Sports was a production company of ESPN Monday Night Football from 1970 to 2005.
  Fact 1.26: ESPN was a production company of ESPN Monday Night Football from 2006 to the present.
  Fact 1.27: The original network of ESPN Monday Night Football was ABC from 1970 to 2005.
  Fact 1.28: The original network of ESPN Monday Night Football is ESPN from 2006 to the present.
  Fact 1.29: ESPN Monday Night Football was broadcast in 480i (SDTV) picture format from 1970 to 2010.
  Fact 1.30: ESPN Monday Night Football was broadcast in 480i (16:9 SDTV) picture format from 2011 to the present.
  Fact 1.31: ESPN Monday Night Football was broadcast in 720p (HDTV) picture format from 2011 to the present.
  Fact 1.32: ESPN Monday Night Football originally released on September 21, 1970.
  Fact 1.33: ESPN Monday Night Football has been released from September 21, 1970 to the present.
  Fact 1.34: The related show of ESPN Monday Night Football is Monday Night Countdown.
  Fact 1.35: The website of ESPN Monday Night Football is espn.go.com/nfl/mnf.

Retrieved items:
<item 1>
Monday Night Football
1987 -- 2005 ) NFL Draft NFL on ABC Sports Football Sunday on ESPN Radio Studio programs The Blitz Monday Night Countdown NFL Matchup NFL Primetime Sunday NFL
Countdown NFL Live NFL Insiders Other football programs Arena Football League on ESPN CFL on TSN ESPN College Football USFL on ESPN Related articles History of
Monday Night Football NFL on television ( history ) Commentators Sean McDonough Play - by - play TBA Color commentary Lisa Salters Sideline reporter Former
commentators Bonnie Bernstein Mike Ditka Jon Gruden Ron Jaworski Suzy Kolber Tony Kornheiser Michele Tafoya Joe Theismann Mike Tirico Dick Vermeil Steve Young
Lore televised by ESPN ESPN takes over MNF 2005 Saints -- Giants / Cowboys -- Redskins Doubleheader 2006 Bears -- Cardinals Comeback Fail Mary Sunday Night
Football era American Bowl ( 1990 - 2005 ) Fútbol Americano Pro Bowls broadcast on ESPN 1988 1990 1991 1992 1994 2005 2006 2015 2016 2017 2018 Music Edd
Kalehoff Johnny Pearson Hank Williams , Jr . Songs `` All My Rowdy Friends Are Here on Monday Night '' `` Heavy
</item 1>

<item 2>
Monday Night Football
2007 ( 8.6 ; 8,277,000 and 11,230,000 ) . Additional NFL game rights ( edit ) Playoff games ( edit ) When ABC first acquired the rights to air MNF in 1970 , it
did not include any playoff games . The network was eventually allowed into the rotation of airing the Super Bowl , starting with Super Bowl XIX in January 1985
. When the league expanded the playoffs from a 10 - team to a 12 - team tournament in 1990 , ABC was then given the rights to air the first two Wild Card
Playoff games . After MNF was awarded to ESPN and Sunday Night Football was acquired by NBC in 2006 , the Wild Card doubleheader that had aired on ABC , as well
as a share of the rotating rights to the Super Bowl , was also given to NBC . On April 22 , 2014 , the NFL announced that it had exercised an option in ESPN 's
recent contract extension for Monday Night Football rights to air a first - round Wild Card playoff game on the channel after the conclusion of the 2014 season
.
</item 2>

<item 3>
Monday Night Football
Monday Night Football - Wikipedia Monday Night Football Jump to : navigation , search For other uses , see Monday Night Football ( disambiguation ) . `` NFL on
ESPN '' redirects here . For the program aired between 1987 and 2005 , see ESPN Sunday Night Football . An automated process has detected links on this page on
the local or global blacklist . If the links are appropriate you may request whitelisting by following these instructions ; otherwise consider removing or
replacing them with more appropriate links . ( To hide this tag , set the `` invisible '' field to `` true '' ) List of blacklisted links : ( show )
http://nfllabor.files.wordpress.com/2013/12/week-161.pdf Triggered by \ bfiles \. wordpress \. com \ b on the global blacklist
https://web.archive.org/web/20131224083130/http://nfllabor.files.wordpress.com/2013/12/week-161.pdf Triggered by \ bfiles \. wordpress \.
</item 3>

<item 4>
Monday Night Football
The San Francisco 49ers won their record 48th Monday Night game with a 28 -- 0 win over the Los Angeles Rams on September 12 , 2016 . The most common Monday
Night Football pairings are Broncos vs. Raiders ( 17 match - ups as of 2013 ) and Cowboys vs. Redskins ( met for a 17th time in 2015 ) . The defunct Candlestick
Park in San Francisco currently holds the record for hosting the most Monday Night Football games , including its 36th and final Monday night game on December
23 , 2013 . Among the active stadiums following the conclusion of the 2013 season , Miami Gardens , Florida 's Hard Rock Stadium has hosted the most games with
32 . As entertainment ( edit ) Monday Night Football has continued to provide as much entertainment as sports throughout its run . In addition to the extra
cameras , the program has also pioneered technological broadcast innovations , such as the use of enhanced slow motion replays and computerized graphics .
</item 4>

<item 5>
Monday Night Football
In 2016 , for the opening week Monday night game ( the second in a doubleheader ) between the Los Angeles Rams and San Francisco 49ers , the ABC - owned
stations in both markets ( KABC - TV and KGO - TV ) would broadcast World News Tonight and DWTS in their live Eastern Time Zone slots , thus airing at 3 : 30
and 5pm PT respectively . Commentators ( edit ) Main article : List of Monday Night Football commentators Foreign - language versions ( edit ) Spanish version (
edit ) Since 2006 , a Spanish - language telecast is also broadcast on ESPN Deportes , the Spanish version of ESPN and on ESPN Latin América featuring NBA and
NFL play - by - play announcer Álvaro Martín , Super Bowl winner Raul Allegre as color commentator and John Sutcliffe as the field reporter . This is the same
crew of La NFL Dominical , the Spanish version of ESPN Sunday Night Football , until 2005 . The announcers of the second game of the 2006 doubleheader were
Eduardo Varela ( play - by - play ) , Robert Abramowitz ( color ) and Georgina Ruiz Sandoval ( field reporter ) .
</item 5>

<item 6>
Monday Night Football
Giants 20 , St. Louis 20 ( OT ) -- October 24 , 1983 Scheduling on local stations ( edit ) From 1970 to 1997 , ABC 's Monday Night Football coverage began at 9
: 00 p.m. Eastern Time , with game kickoff typically occurring at seven minutes past the hour . Coverage was moved one hour earlier to 8 : 00 p.m. Eastern Time
in 1998 , with a pre-game show titled Monday Night Blast , hosted by Chris Berman from the ESPN Zone restaurant in Baltimore preceding the start of the game at
8 : 20 p.m. This was done mainly to address ABC 's inability to find a suitable 8 : 00 p.m. lead - in program for MNF since MacGyver ended its run in 1992 ( not
even two other series from MacGyver 's production company Paramount Television -- The Young Indiana Jones Chronicles and The Marshal -- saw success , despite
the former 's ties to Paramount 's Indiana Jones film series ) , and to allow stations to start their late local newscasts nearer to their regular times .
</item 6>

<item 7>
Monday Night Football
Jr . Songs `` All My Rowdy Friends Are Here on Monday Night '' `` Heavy Action '' `` Start Me Up '' `` The Party 's Over '' Yearly results Monday night NFL
games prior to 1970 1970 -- 1989 1990 -- 2009 2010 -- present National Football League on television and radio Broadcast partners ABC ( AFL ) CBS Fox NBC
Defunct networks DuMont Sports Network Monday Night Football History Monday Night Countdown Results Games prior to 1970 1970 -- 1989 1990 -- 2009 2010 --
present Sunday Night Football ESPN NBC TNT Results ESPN NBC TNT Pregame TV programs The NFL Today CBS Fox NFL Sunday ESPN Sunday NFL Countdown Monday Night
Countdown NBC The NFL on NBC pregame show Football Night in America NFL Network List of programs NFL AM NFL Classics NFL GameDay NFL Replay NFL Total Access The
Timeline Thursday Night Football Results ( 2006 -- present ) 2007 New England Patriots -- New York Giants game Miracle in Motown NFL Films TV programs Football
Follies A Football Life Full Color Football Hard Knocks Inside the NFL NFL Dream Season NFL Films Game of the Week NFL 's Greatest Games NFL Matchup NFL Top 10
NFL Top 100 Other
</item 7>

<item 8>
Monday Night Football
go.com/nfl/mnf ESPN Monday Night Football ( abbreviated as MNF and also known as ESPN Monday Night Football on ABC for rare live special broadcast ) is a live
television broadcast of weekly National Football League ( NFL ) games on ESPN in the United States . From 1970 to 2005 , it aired on sister broadcast network
ABC . Monday Night Football was , along with Hallmark Hall of Fame and the Walt Disney anthology television series , one of the longest - running prime time
programs ever on commercial network television , and one of the highest - rated , particularly among male viewers . MNF is preceded on air by Monday Night
Countdown served by Applebee 's . Monday Night Football is also broadcast in Canada on TSN and RDS , and in most of Europe . On September 7 , 2013 , the NFL
announced that British Eurosport would show Monday Night Football games live in the United Kingdom for the 2013 and 2014 seasons . The telecasts are also seen
in most of Australia on ESPN Australia , in Portugal on SportTV 3 and SportTV HD and on TV 2 Sport in Denmark , and in some other regions of the world outside
the U.S.
</item 8>

<item 9>
Monday Night Football
of seasons 47 ( NFL seasons ) No. of episodes 718 ( games ) Production Executive producer ( s ) Norby Williamson ( 2006 -- present ) Producer ( s ) Roger Lewin
Jay Rothman Suzy Kolber ( uncredited ; 2006 -- present ) Location ( s ) Various NFL stadiums ( game telecasts ) ESPN Center , Bristol , Connecticut ( studio
segments ) Camera setup Multi-camera Running time 3 - 4 hours Production company ( s ) National Football League ABC Sports ( 1970 -- 2005 ) ESPN ( 2006 --
present ) Release Original network ABC ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Picture format 480i ( SDTV ) ( 1970 -- 2010 ) , 480i ( 16 : 9 SDTV ) ( 2011 --
present ) , 720p ( HDTV ) ( 2011 -- present ) Original release September 21 , 1970 ( 1970 - 09 - 21 ) -- present Chronology Related shows Monday Night Countdown
External links Website espn.go.
</item 9>

<item 10>
Monday Night Football
on ESPN International . A Spanish - language version airs on ESPN Deportes in the U.S. and on ESPN International in Latin America , while a Portuguese version
airs on ESPN Brasil . Per an NFL broadcasting policy intended to allow those who do not subscribe to cable or satellite television to see games televised by a
pay television network , the games are also made available on over-the - air television stations in each participating team 's local market . On September 8 ,
2011 , the first day of the 2011 regular season , ESPN extended its contract for Monday Night Football for eight additional seasons , giving it rights to the
broadcasts until 2021 . The new deal , valued between $14.2 billion and $15.2 billion , also gives ESPN rights to expanded highlights , international and
streaming rights , and possibly a wild - card playoff game . Cable television providers condemned the new contract , noting that ESPN has the highest
retransmission consent fees of any national cable television channel , nearly seven times higher than the nearest competitor ( TNT ) , and raises fees on an
annual basis .
</item 10>

<item 11>
Monday Night Football
However , the forecasting abilities of the NFL 's scheduling officials have exhibited uncanny proficiency . Many MNF games occurring later in the season feature
at least one team that is either headed to the playoffs or must win the MNF game to clinch a playoff spot . The problem of having a national spotlight game
which during the season 's most critical weeks late in the year probably would not show the most important game of the week was long known by the league and
network . As a result of this , the NFL wished to move the `` Game of the Week '' idea to Sunday nights as to make flex scheduling possible . This was a move
which would ultimately mean the end of Monday Night Football on ABC ( cable games are protected from the NFL 's flexible scheduling rule adopted for the 2006 --
07 season ; the new rule applies only to CBS , Fox , and NBC 's Sunday night games ) . The league currently has no interest in expanding flexible scheduling to
include Monday Night Football , citing the logistical issues of moving games back and forth between Sundays and Mondays . Franchises with the most appearances (
edit ) The franchise with the most Monday night appearances is the Miami Dolphins .
</item 11>

<item 12>
Monday Night Football
From 2003 to 2005 , one game was played on Thursday and another Monday under the Monday Night Football banner . Starting in 2006 , when the series moved to
cable , two games are played on the opening Monday night to capitalize on fan interest during `` NFL Kickoff Weekend '' . Monday night games early in the season
are often highly anticipated since records are new , teams usually are showcasing fresh talent and potential , and storylines coming into the season are often
played out as fans try to see if these hyped teams are up to form . Since no one knows during the first month of the season if a team is indeed good , or will
rebound from a difficult start , interest is usually high for the first few weeks of the MNF season . Since the MNF schedule is set in April and can not be
changed , the league and network can not guarantee a late season matchup will have any significance or be highly anticipated .
</item 12>

<item 13>
Monday Night Football
wordpress \. com \ b on the global blacklist ESPN Monday Night Football Genre NFL game telecasts Created by Roone Arledge Directed by Chet Forte ( 1970 -- 1986
) Larry Kamm ( 1987 ) Craig Janoff ( 1988 -- 1999 ) Drew Esocoff ( 2000 -- 2005 ) Chip Dean ( 2006 -- present ) Presented by Commentators : Sean McDonough Lisa
Salters Studio hosts : Suzy Kolber Steve Young Randy Moss Matt Hasselbeck Charles Woodson Opening theme `` Score '' by Bob 's Band ( 1970 -- 1975 ) `` All My
Rowdy Friends Are Here on Monday Night '' by Hank Williams , Jr. ( 1989 -- 2011 ; 2017 -- present ) `` Heavy Action '' by Johnny Pearson ( 1976 -- 1988 ; 2011
-- 2016 ) ( used as secondary theme from 1989 to 2011 and again from 2017 -- present ) Country of origin United States Original language ( s ) English No. of
seasons 47 ( NFL seasons ) No.
</item 13>

<item 14>
Monday Night Football
September 7 , 2013 . Retrieved September 7 , 2013 . Jump up ^ Leonard Shapiro ; Mark Maske ( April 19 , 2005 ) . `` ' Monday Night Football ' Changes the
Channel '' . The Washington Post . The Washington Post Company . p . A1 . Jump up ^ `` Updated : ESPN Kicks Off New Eight - Year , $14 Billion NFL Deal '' .
Multichannel News . NewBay Media . September 8 , 2011 . Jump up ^ Claire Atkinson ( September 10 , 2011 ) . `` Cable operators rip ESPN 's $15 B rights deal
with NFL '' . New York Post . News Corp . Retrieved September 11 , 2011 . Jump up ^ `` What to Look For -- A Look Back ( Week 5 ) '' ( PDF ) . National Football
League . December 23 , 2013 . Archived ( PDF ) from the original on December 24 , 2013 . Retrieved April 1 , 2014 .
</item 14>

<item 15>
Monday Night Football
Radio broadcasts ( edit ) Main articles : NFL on Westwood One Sports and NFL on NBC Radio Monday Night Football has also been carried on national radio networks
over the years . The Mutual Broadcasting System aired the games initially , with Van Patrick ( 1972 -- 1973 ) , Lindsey Nelson ( 1974 -- 1977 ) and Al Wester
announcing . CBS Radio took over the rights in 1978 with Jack Buck and Hank Stram commentating . After a two - year stint ( 1985 -- 1986 ) with Don Criqui and
Bob Trumpy calling the games on NBC Radio , Buck and Stram resumed with CBS Radio in 1987 . In 1996 , Howard David and Matt Millen replaced Buck and Stram .
Marv Albert and Boomer Esiason were the MNF radio voices from 2002 to 2009 , with Kevin Harlan replacing Albert in 2010 . Kurt Warner joined the crew in 2014
for games when Esiason is unavailable . In the 1990s , CBS Radio purchased a controlling stake in Westwood One , which in turn had bought out both the NBC and
Mutual networks .
</item 15>

<item 16>
Monday Night Football
As of 2008 , Westwood One was no longer controlled by CBS , but the network retained its NFL broadcast rights . In 2011 , Westwood One was purchased by Dial
Global . Then in 2014 , Dial Global , including Westwood One , was acquired by Cumulus Media . The Spanish - language broadcast is carried on ESPN Deportes
Radio . Nielsen ratings ( edit ) This article needs to be updated . Please update this article to reflect recent events or newly available information . (
December 2016 ) The highest - rated Monday Night Football telecast on ABC was the Miami Dolphins ' victory over the previously undefeated Chicago Bears on
December 2 , 1985 , which drew a national Nielsen rating of 29.6 and a share of 46 . ABC 's lowest - rated MNF game was the St. Louis Rams ' defeat of the Tampa
Bay Buccaneers on October 18 , 2004 , which drew a 7.7 rating . During the 1995 -- 1996 television season , Monday Night Football averaged a 17.1 household
rating . Its main competitor , Murphy Brown on CBS , averaged a 12.3 rating .
</item 16>

<item 17>
Monday Night Football
Eastern Time ( New England Patriots at Miami Dolphins ) ran past the scheduled time period . 2012 summary ( edit ) Lisa Salters was named the permanent solo
sideline reporter for the 2012 season . In addition , color commentator Ron Jaworski did not return to the program . As a result , Jon Gruden became the solo
color commentator , with MNF going back to a two - man booth for the first time since its final season on ABC ( 2005 ) . MNF 's opening graphic sequence , which
showed the helmet logos of the game 's two participating NFL teams and then the program 's logo , was seen before the Monday Night Football Launch segment .
2013 -- 14 summary ( edit ) The opening animation sequence begins with an image of a 2014 GMC Sierra ( GMC paid for product placement ) and then goes into a
timeline of historical events that occurred during the Monday Night Football era , including some highlights of MNF games from the previous 43 seasons up to
2012 .
</item 17>

<item 18>
Monday Night Football
6 2016 summary 2.2. 7 2017 summary 3 Theme music 4 Digital on - screen graphics 4.1 1997 -- 2005 4.2 2006 -- present 5 Scoring records 6 Scheduling on local
stations 7 Commentators 8 Foreign - language versions 8.1 Spanish version 8.2 Portuguese version 9 Radio broadcasts 10 Nielsen ratings 11 Additional NFL game
rights 11.1 Playoff games 11.2 Pro Bowl 12 See also 13 Footnotes 14 References 15 Further reading 16 External links Overview ( edit ) This section needs
expansion . You can help by adding to it . ( November 2010 ) See also : History of Monday Night Football After 45 seasons , there now have been a total of 730
games televised by the Monday Night Football franchise . Scheduling problems ( edit ) To avoid any scheduling unfairness where , just before the first playoff
game , a team may have five days off and others six , there is no Monday night game during the final week of the regular season .
</item 18>

<item 19>
Monday Night Football
The Kansas City Chiefs defeated the Houston Texans 30 -- 0 . The ESPN / ABC simulcast continued for the 2016 season as well . Pro Bowl ( edit ) ABC televised
the Pro Bowl from 1975 to 1987 , and again from 1995 to 2003 . As part of their 2011 rights agreement , ESPN was given the exclusive rights to the Pro Bowl from
2015 through 2022 . Starting in 2018 , it will be simulcast on ABC . See also ( edit ) NFL on CBS Fox NFL NBC Sunday Night Football Monday night games before
1970 Monday Night Mayhem , a 2002 television film about the origin of Monday Night Football Footnotes ( edit ) Jump up ^ Does not include the game on December 3
, 1978 , which occurred on a Sunday , but was televised by ABC 's Monday Night Football television crew . References ( edit ) Jump up ^ `` British Eurosport to
air NFL 's Monday Night Football in UK '' . NFL UK . September 7 , 2013 . Retrieved September 7 , 2013 .
</item 19>

<item 20>
Monday Night Football
The layout is standard , with teams on the background of their color , with timeout indicators also displaying in team colors . Experimentally , the score bar
`` auto - hides '' itself during plays , though it is shown permanently during the final two minutes of each half and , if necessary , overtime . This is also
the first time that ESPN has used the full 16 : 9 frame for its NFL graphics . Scoring records ( edit ) See also : List of Monday Night Football results ( 1970
-- 89 ) , List of Monday Night Football results ( 1990 -- 2009 ) , and List of Monday Night Football results ( 2010 -- present ) Most points 59 -- Philadelphia
Eagles , November 15 , 2010 vs. Washington Redskins 55 -- Indianapolis Colts , October 31 , 1988 vs. Denver Broncos 52 -- San Francisco 49ers , December 23 ,
1991 vs. Chicago Bears 52 -- San Diego Chargers , December 20 , 1982 vs. Cincinnati Bengals 51 -- New Orleans Saints , November 24 , 2008 vs.
</item 20>
=== END ITEM id=c0c75083e2601027 ===

=== ITEM id=3384808a543fa5a9 ===
Gold sentences and facts:
Sentence 0: Polar moment of inertia is a quantity used to predict an object 's ability to resist torsion , in objects ( or segments of objects ) with an invariant circular cross section and no significant warping or out - of - plane deformation . It is used to calculate the angular displacement of an object subjected to a torque . It is analogous to the area moment of inertia , which characterizes an object 's ability to resist bending and is required to calculate displacement .
  Fact 0.0: Polar moment of inertia is a quantity used to predict an object's ability to resist torsion.
  Fact 0.1: Polar moment of inertia predicts torsion resistance for objects, or segments of objects, with an invariant circular cross section.
  Fact 0.2: Polar moment of inertia predicts torsion resistance for objects with no significant warping or out-of-plane deformation.
  Fact 0.3: Polar moment of inertia is used to calculate the angular displacement of an object subjected to a torque.
  Fact 0.4: Polar moment of inertia is analogous to the area moment of inertia.
  Fact 0.5: The area moment of inertia characterizes an object's ability to resist bending.
  Fact 0.6: The area moment of inertia is required to calculate displacement.

Retrieved items:
<item 1>
Polar moment of inertia
Torsional stresses : τ = T r J z ( \ displaystyle \ tau = ( \ frac ( Tr ) ( J_ ( z ) ) ) ) where T ( \ displaystyle T ) is the torque , r ( \ displaystyle r )
is the distance from the center and J z ( \ displaystyle J_ ( z ) ) is the polar moment of area . In a circular shaft , the shear stress is maximal at the
surface of the shaft . Sample calculation ( edit ) The rotor of a modern steam turbine . Calculation of the steam turbine shaft radius for a turboset :
Assumptions : Power carried by the shaft is 1000 MW ; this is typical for a large nuclear power plant . Yield stress of the steel used to make the shaft ( τ )
is : 250 × 10 N / m2 . Electricity has a frequency of 50 Hz ; this is the typical frequency in Europe . In North America the frequency is 60 Hz . This is
assuming that there is a 1 : 1 correlation between rotational velocity of turbine and the frequency of mains power .
</item 1>

<item 2>
Earth's magnetic field
Spherical harmonics ( edit ) See also : Multipole expansion Schematic representation of spherical harmonics on a sphere and their nodal lines . P is equal to 0
along m great circles passing through the poles , and along l - m circles of equal latitude . The function changes sign each ltime it crosses one of these lines
. Example of a quadrupole field . This can also be constructed by moving two dipoles together . The most common way of analyzing the global variations in the
Earth 's magnetic field is to fit the measurements to a set of spherical harmonics . This was first done by Carl Friedrich Gauss . Spherical harmonics are
functions that oscillate over the surface of a sphere . They are the product of two functions , one that depends on latitude and one on longitude . The function
of longitude is zero along zero or more great circles passing through the North and South Poles ; the number of such nodal lines is the absolute value of the
order m . The function of latitude is zero along zero or more latitude circles ; this plus the order is equal to the degree l .
</item 2>

<item 3>
Polar moment of inertia
In such cases , the torsion constant can be substituted instead . In objects with significant cross-sectional variation ( along the axis of the applied torque )
, which can not be analyzed in segments , a more complex approach may have to be used . See 3 - D elasticity . However the polar moment of area can be used to
calculate the moment of inertia of an object with arbitrary cross-section . Definition ( edit ) A schematic showing how the polar moment of area is calculated
for an arbitrary shape about an axis o. ρ is the radial distance to the element dA .
</item 3>

<item 4>
Polar moment of inertia
Englewood Cliffs , NJ . 1995 . ISBN 0 - 13 - 137589 - X . Jump up ^ http://www.efunda.com/math/areas/MomentOfInertia.cfm Jump up ^ Blodgeit . Design of Welded
Structures ( 1982 ) . Section 2.10. 2 . Jump up ^ `` What is the difference between the Polar Moment of Inertia , IPIP and the torsional constant , JTJT of a
cross section ? '' .
</item 4>

<item 5>
Polar moment of inertia
. first1 = missing last1 = in Authors list ( help ) External links ( edit ) Torsion of Shafts - engineeringtoolbox.com Elastic Properties and Young Modulus for
some Materials - engineeringtoolbox.com Retrieved from `` https://en.wikipedia.org/w/index.php?title=Polar_moment_of_inertia&oldid=805920942 '' Categories :
Continuum mechanics Mechanics Hidden categories : CS1 errors : missing author or editor Talk Contents About Wikipedia Eesti 한국어 עברית Magyar Русский Simple
English Українська 中文 Edit links This page was last edited on 18 October 2017 , at 13 : 57 . About Wikipedia
</item 5>

<item 6>
Polar moment of inertia
Moment of inertia is , strictly , the second moment of mass with respect to distance from an axis : I = ∫ m r 2 d m ( \ displaystyle I = \ int _ ( m ) r ^ ( 2 )
\ mathrm ( d ) m ) , where r is the distance to some potential rotation axis , and the integral is over all the infinitesimal elements of mass , dm , in a three
- dimensional space occupied by an object . The MOI , in this sense , is the analog of mass for rotational problems . Contents ( hide ) 1 Limitations 2
Definition 3 Unit 4 Conversion from Area Moment of Inertia 5 Application 6 Sample calculation 7 Comparing various moments of inertias for a cylinder 7.1 Polar
moment of inertia 8 See also 9 References 10 External links Limitations ( edit ) The polar moment of area can not be used to analyze shafts with non-circular
cross-sections . In such cases , the torsion constant can be substituted instead .
</item 6>

<item 7>
Polar moment of inertia
The angular frequency can be calculated with the following formula : ω = 2 π f ( \ displaystyle \ omega = 2 \ pi f ) The torque carried by the shaft is related
to the power by the following equation : P = T ω ( \ displaystyle P = T \ omega ) The angular frequency is therefore 314.16 rad / s and the torque 3.1831 × 10 N
m . The maximal torque is : T max = τ max J z r ( \ displaystyle T_ ( \ max ) = ( \ frac ( \ tau _ ( \ max ) J_ ( z ) ) ( r ) ) ) After substitution of the
polar moment of inertia the following expression is obtained : r = 2 T max π τ max 3 ( \ displaystyle r = ( \ sqrt ( ( 3 ) ) ( \ frac ( 2T_ ( \ max ) ) ( \ pi \
tau _ ( \ max ) ) ) ) ) The radius is 0.200 m .
</item 7>

<item 8>
Polar moment of inertia
Conversion from area moment of inertia ( edit ) By the perpendicular axis theorem , the following equation relates I to the area moments of inertia about the
other two mutually perpendicular axes : I z = I x + I y ( \ displaystyle I_ ( z ) = I_ ( x ) + I_ ( y ) ) I x = I y ( \ displaystyle I_ ( x ) = I_ ( y ) ) is
only true for a circular or hollow circular section with a constant thickness . For non circular cross section analytical formulas are needed : torsion constant
. Second moment of inertia , I , is the resistance of a solid to being twisted . Polar moment of inertia , I or J , is the inertia moment of a rotating solid
Application ( edit ) The polar moment of area appears in the formulae that describe torsional stress and angular displacement .
</item 8>

<item 9>
South Pole
Centrifugal force from the spin of the planet pulls the atmosphere toward the equator . The South Pole is colder than the North Pole because of the elevation
difference . The North Pole is a few feet from sea level . In midsummer , as the sun reaches its maximum elevation of about 23.5 degrees , high temperatures at
the South Pole in January average at − 25.9 ° C ( − 15 ° F ) . As the six - month `` day '' wears on and the sun gets lower , temperatures drop as well : they
reach − 45 ° C ( − 49 ° F ) around sunset ( late March ) and sunrise ( late September ) . In midwinter , the average temperature remains steady at around − 58 °
C ( − 72 ° F ) .
</item 9>

<item 10>
Earth's magnetic field
The two poles wander independently of each other and are not directly opposite each other on the globe . They can migrate rapidly : movements of up to 40
kilometres ( 25 mi ) per year have been observed for the North Magnetic Pole . Over the last 180 years , the North Magnetic Pole has been migrating
northwestward , from Cape Adelaide in the Boothia Peninsula in 1831 to 600 kilometres ( 370 mi ) from Resolute Bay in 2001 . The magnetic equator is the line
where the inclination is zero ( the magnetic field is horizontal ) . The global definition of the Earth 's field is based on a mathematical model . If a line is
drawn through the center of the Earth , parallel to the moment of the best - fitting magnetic dipole , the two positions where it intersects the Earth 's
surface are called the North and South geomagnetic poles . If the Earth 's magnetic field were perfectly dipolar , the geomagnetic poles and magnetic dip poles
would coincide and compasses would point towards them . However , the Earth 's field has a significant non-dipolar contribution , so the poles do not coincide
and compasses do not generally point at either .
</item 10>

<item 11>
Polar moment of inertia
Polar moment of inertia - wikipedia Polar moment of inertia Jump to : navigation , search Polar moment of inertia is a quantity used to predict an object 's
ability to resist torsion , in objects ( or segments of objects ) with an invariant circular cross section and no significant warping or out - of - plane
deformation . It is used to calculate the angular displacement of an object subjected to a torque . It is analogous to the area moment of inertia , which
characterizes an object 's ability to resist bending and is required to calculate displacement . The larger the polar moment of area , the less the beam will
twist , when subjected to a given torque . Polar moment of area should not be confused with moment of inertia , which characterizes an object 's angular
acceleration due to a torque . See moment ( physics ) .
</item 11>

<item 12>
North Pole
2 MLAE 2009 Expedition 2.4. 3 MLAE 2013 Expedition 3 Day and night 4 Time 5 Climate 6 Flora and fauna 7 Territorial claims to the North Pole and Arctic regions
8 Cultural associations 9 See also 10 Notes 11 References 12 Further reading 13 External links Precise definition ( edit ) See also : Polar motion The Earth 's
axis of rotation -- and hence the position of the North Pole -- was commonly believed to be fixed ( relative to the surface of the Earth ) until , in the 18th
century , the mathematician Leonhard Euler predicted that the axis might `` wobble '' slightly . Around the beginning of the 20th century astronomers noticed a
small apparent `` variation of latitude , '' as determined for a fixed point on Earth from the observation of stars . Part of this variation could be attributed
to a wandering of the Pole across the Earth 's surface , by a range of a few metres . The wandering has several periodic components and an irregular component .
</item 12>

<item 13>
Earth's magnetic field
The best fitting dipole is tilted at an angle of about 10 ° with respect to the rotational axis , as described earlier . Radial dependence ( edit ) Spherical
harmonic analysis can be used to distinguish internal from external sources if measurements are available at more than one height ( for example , ground
observatories and satellites ) . In that case , each term with coefficient g or h can be split into two terms : one that decreases with radius as 1 / r and one
that increases with radius as r . The increasing terms fit the external sources ( currents in the ionosphere and magnetosphere ) . However , averaged over a few
years the external contributions average to zero . The remaining terms predict that the potential of a dipole source ( l = 1 ) drops off as 1 / r . The magnetic
field , being a derivative of the potential , drops off as 1 / r . Quadrupole terms drop off as 1 / r , and higher order terms drop off increasingly rapidly
with the radius . The radius of the outer core is about half of the radius of the Earth .
</item 13>

<item 14>
Polar moment of inertia
If one adds a factor of safety of 5 and re-calculates the radius with the maximal stress equal to the yield stress / 5 the result is a radius of 0.343 m , or a
diameter of 69 cm , the approximate size of a turboset shaft in a nuclear power plant . Comparing various moments of inertias for a cylinder ( edit ) Polar
moment of inertia ( edit ) Hollow cylinder I z = π ( D 4 − d 4 ) 32 ( \ displaystyle I_ ( z ) = ( \ frac ( \ pi \ left ( D ^ ( 4 ) - d ^ ( 4 ) \ right ) ) ( 32
) ) ) Mass moment of inertia J z = I z ρ l = π ρ l ( D 4 − d 4 ) 32 ( \ displaystyle J_ ( z ) = I_ ( z ) \ rho l = ( \ frac ( \ pi \ rho l \ left ( D ^ ( 4 ) -
d ^ ( 4 ) \ right ) ) ( 32 ) ) ) Solid cylinder I z = π D 4 32 ( \ displaystyle I_ ( z ) = ( \ frac
</item 14>

<item 15>
Polar moment of inertia
= π D 4 32 ( \ displaystyle I_ ( z ) = ( \ frac ( \ pi D ^ ( 4 ) ) ( 32 ) ) ) Mass moment of inertia J z = I z ρ l = π ρ l D 4 32 ( \ displaystyle J_ ( z ) = I_
( z ) \ rho l = ( \ frac ( \ pi \ rho lD ^ ( 4 ) ) ( 32 ) ) ) where : d ( \ displaystyle d ) is the inner diameter in m D ( \ displaystyle D ) is the outside
diameter in m J z ( \ displaystyle J_ ( z ) ) is the mass moment of inertia in kg m l ( \ displaystyle l ) is the length of cylinder in m ρ ( \ displaystyle \
rho ) is the specific mass in kg / m See also ( edit ) Torsion constant Torsion spring Torsion bar Area moment of inertia References ( edit ) Jump up ^ Ugural
AC , Fenster SK . Advanced Strength and Applied Elasticity . 3rd Ed . Prentice - Hall Inc . Englewood Cliffs , NJ . 1995 .
</item 15>

<item 16>
Polar moment of inertia
I z = ∫ A ρ 2 d A ( \ displaystyle I_ ( z ) = \ int _ ( A ) \ rho ^ ( 2 ) \ , dA ) I = the polar moment of area about the axis z dA = an elemental area ρ = the
radial distance to the element dA from the axis z For a circular section with radius r : I z = ∫ 0 2 π ∫ 0 r ρ 2 ρ d ρ d φ = π r 4 2 ( \ displaystyle I_ ( z ) =
\ int _ ( 0 ) ^ ( 2 \ pi ) \ int _ ( 0 ) ^ ( r ) \ rho ^ ( 2 ) \ rho \ , d \ rho \ , d \ phi = ( \ frac ( \ pi r ^ ( 4 ) ) ( 2 ) ) ) Unit ( edit ) The SI unit
for polar moment of area , like the area moment of inertia , is meter to the fourth power ( m ) .
</item 16>

<item 17>
South Pole
2 ) − 49.6 ( − 57.3 ) − 53.0 ( − 63.4 ) − 53.6 ( − 64.5 ) − 54.5 ( − 66.1 ) − 55.2 ( − 67.4 ) − 54.9 ( − 66.8 ) − 54.4 ( − 65.9 ) − 48.4 ( − 55.1 ) − 36.2 ( −
33.2 ) − 26.3 ( − 15.3 ) − 45.8 ( − 50.4 ) Daily mean ° C ( ° F ) − 28.4 ( − 19.1 ) − 40.9 ( − 41.6 ) − 53.7 ( − 64.7 ) − 57.8 ( − 72 ) − 58.0 ( − 72.4 ) − 58.9
( − 74 ) − 59.8 ( − 75.6 ) − 59.7 ( − 75.5 ) − 59.1 ( − 74.4 ) − 51.
</item 17>

<item 18>
Polar moment of inertia
See moment ( physics ) . Note : It has become common to use moment of inertia ( MOI ) to refer to either or both of the planar second moment of area , I = ∫ A x
2 d A ( \ displaystyle I = \ int _ ( A ) x ^ ( 2 ) \ , \ mathrm ( d ) A ) , where x is the distance to some reference plane , or the polar second moment of area
, I = ∫ A r 2 d A ( \ displaystyle I = \ int _ ( A ) r ^ ( 2 ) \ , \ mathrm ( d ) A ) , where r is the distance to some reference axis . In each case the
integral is over all the infinitesimal elements of area , dA , in some two - dimensional cross-section .
</item 18>

<item 19>
North Pole
The wandering has several periodic components and an irregular component . The component with a period of about 435 days is identified with the eight - month
wandering predicted by Euler and is now called the Chandler wobble after its discoverer . The exact point of intersection of the Earth 's axis and the Earth 's
surface , at any given moment , is called the `` instantaneous pole '' , but because of the `` wobble '' this can not be used as a definition of a fixed North
Pole ( or South Pole ) when metre - scale precision is required . It is desirable to tie the system of Earth coordinates ( latitude , longitude , and elevations
or orography ) to fixed landforms . Of course , given plate tectonics and isostasy , there is no system in which all geographic features are fixed . Yet the
International Earth Rotation and Reference Systems Service and the International Astronomical Union have defined a framework called the International
Terrestrial Reference System .
</item 19>

<item 20>
Atwood machine
a = g m 1 − m 2 m 1 + m 2 ( \ displaystyle a = g ( m_ ( 1 ) - m_ ( 2 ) \ over m_ ( 1 ) + m_ ( 2 ) ) ) For example , substituting into m 1 a = m 1 g − T ( \
displaystyle m_ ( 1 ) a = m_ ( 1 ) g-T ) , results in T = 2 g m 1 m 2 m 1 + m 2 = 2 g 1 / m 1 + 1 / m 2 ( \ displaystyle T = ( 2gm_ ( 1 ) m_ ( 2 ) \ over m_ ( 1
) + m_ ( 2 ) ) = ( 2g \ over 1 / m_ ( 1 ) + 1 / m_ ( 2 ) ) ) Equations for a pulley with inertia and friction ( edit ) For very small mass differences between m
and m , the rotational inertia I of the pulley of radius r can not be neglected .
</item 20>
=== END ITEM id=3384808a543fa5a9 ===

=== ITEM id=22ac87c6628e13cd ===
Gold sentences and facts:
Sentence 0: Pagliacci (] ; literal translation, "Clowns") is an Italian opera in a prologue and two acts, with music and libretto by Ruggero Leoncavallo.
  Fact 0.0: Pagliacci is an Italian opera.
  Fact 0.1: Pagliacci has a prologue and two acts.
  Fact 0.2: Pagliacci has music and libretto by Ruggero Leoncavallo.
  Fact 0.3: The literal translation of Pagliacci is 'Clowns'.
Sentence 1: Suor Angelica (Sister Angelica) is an opera in one act by Giacomo Puccini to an original Italian libretto by Giovacchino Forzano.
  Fact 1.0: Suor Angelica (Sister Angelica) is an opera.
  Fact 1.1: Suor Angelica is in one act.
  Fact 1.2: Suor Angelica is by Giacomo Puccini.
  Fact 1.3: Suor Angelica has an original Italian libretto by Giovacchino Forzano.

Retrieved items:
<item 1>
Il trittico
Il trittico ("The Triptych") is the title of a collection of three one-act operas, "Il tabarro", "Suor Angelica", and "Gianni Schicchi", by Giacomo Puccini.

 The work received its world premiere at the Metropolitan Opera on 14 December 1918.
</item 1>

<item 2>
Anna Nechaeva
Anna Nechaeva is Russian soprano singer who was born in Saratov and used attend its Conservatory in 1996.

 Later she was offered to perform the role of "Tatiana" in "Eugene Onegin" at the Saint Petersburg Conservatory and by 2003 became a soloist at the Saint
Petersburg Opera where she continued her original role as well as other title roles in Giacomo Puccini's "Gianni Schicchi", Madama Butterfly, and "Suor
Angelica".

 From 2008 to 2011 she became a soloist at the Mikhaylovsky Theatre where she performed roles of "Nedda" in "Pagliacci" and "Rachel" in "The Jews" as well as
the title roles of "Rusalka" and of course "Tatiana" in "Eugene Onegin".

 In 2012, she made her first public appearance with Bolshoi Theatre where she sang in "The Enchantress" portraying "Nastasya" becoming soloist there the same
year.
</item 2>

<item 3>
The Consul
The Consul is an opera in three acts with music and libretto by Gian Carlo Menotti, his first full-length opera.
</item 3>

<item 4>
Stiffelio
Stiffelio is an opera in three acts by Giuseppe Verdi, from an Italian libretto by Francesco Maria Piave.

 The origin of this was the novel “Le pasteur d’hommes”, by Émile Souvestre, which was published in 1838.

 This was adapted into the French play "Le pasteur, ou L'évangile et le foyer" by Émile Souvestre and Eugène Bourgeois.

 That was in turn translated into Italian by Gaetano Vestri as "Stifellius"; this formed the basis of Piave's libretto.
</item 4>

<item 5>
Pagliacci
Pagliacci (] ; literal translation, "Clowns") is an Italian opera in a prologue and two acts, with music and libretto by Ruggero Leoncavallo.

 It is the only Leoncavallo opera that is still widely performed.

 Opera companies have frequently staged "Pagliacci" with "Cavalleria rusticana" by Mascagni, a double bill known colloquially as 'Cav and Pag'.
</item 5>

<item 6>
Rita Fornia
Rita Fornia (17 July 1878 – 27 October 1922) was an American opera singer.

 She began her career in Europe at the beginning of the 20th century singing coloratura soprano roles.

 Early on in her career her voice darkened and dropped slightly causing her to focus more within the mezzo-soprano repertoire while still singing some soprano
roles.

 She joined the Metropolitan Opera company in 1907 where she performed regularly in mostly supporting roles until her retirement in 1922.

 She is best remembered today for portraying the role of the Abbess in the original production of Puccini's "Suor Angelica" in 1918.
</item 6>

<item 7>
Anna Aglatova
There, in 2006, she sang the role of "Susanna" at the "The Marriage of Figaro" which was performed at the Moscow International Performance Arts Center and was
directed by Tatjana Guerbaca while Teodor Currentzis was its conductor.

 In 2008 she became an All-Russian Festival winner, and next year became "Triumph prize" recipient.
</item 7>

<item 8>
Anna Nechaeva
After her debut, she performed such roles as "Iolanta" in an opera of the same name as well as "Liu" in "Turandot" and "Yaroslavna" in "Prince Igor".
</item 8>

<item 9>
The Carp (opera)
The Carp is a one-act comic opera (styled "a whimsicality") with a libretto by Frank Desprez and music by Alfred Cellier.

 It was first produced at the Savoy Theatre from 13 February 1886 to 19 January 1887, as a companion piece to "The Mikado".

 It was then revived as companion to "Ruddigore" from 21 February 1887 to 5 November 1887.

 The piece also toured throughout 1888.
</item 9>

<item 10>
Suor Angelica
Suor Angelica (Sister Angelica) is an opera in one act by Giacomo Puccini to an original Italian libretto by Giovacchino Forzano.

 It is the second opera of the trio of operas known as "Il trittico" ("Triptych").

 It received its world premiere at the Metropolitan Opera on December 14, 1918.
</item 10>

<item 11>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 11>

<item 12>
L'Arlésienne (Bizet)
Georges Bizet composed L'Arlésienne as incidental music to Alphonse Daudet's play of the same name, usually translated as "The Girl from Arles".

 It was first performed on 1 October 1872 at the Vaudeville Theatre (now a cinema known as the Gaumont Opéra).

 Bizet's music consists of 27 numbers (some only a few bars) for voice, chorus, and small orchestra, ranging from short solos to longer entr'actes. Bizet
himself played the harmonium backstage at the premiere performance.
</item 12>

<item 13>
Operalia, The World Opera Competition
Operalia, The World Opera Competition is an annual international competition for young opera singers.

 Founded in 1993 by Plácido Domingo, the competition has helped launch the careers of several important artists, such as Joseph Calleja, Giuseppe Filianoti,
Rolando Villazón, José Cura, Joyce DiDonato, Elizabeth Futral, Inva Mula, Ana María Martínez and Sonya Yoncheva.
</item 13>

<item 14>
Senza sangue
Senza sangue (Without blood) an opera in one act by Péter Eötvös with a libretto by Mari Mezei.

 It is based on the second part of the novel of the same name by Alessandro Baricco and is intended to be performed jointly with Béla Bartók's one-act
"Bluebeard's Castle".

 The concert première was given by the Cologne Philharmonic Orchestra on 1 May 2015.

 It was premièred in full on 15 May 2016 at the Festival d'Avignon.

 It is his tenth opera.

 Anne Sofie von Otter, who gave the New York première with the New York Philharmonic, said: "“The piece is not at all easy for the two singers... [It’s] hard to
find the pitch; you have to work it into the voice, unless of course you happen to have perfect pitch, which I don’t."
</item 14>

<item 15>
Giovacchino Forzano
Giovacchino Forzano (] ; 19 November 1884 – 28 October 1970) was an Italian playwright, librettist, stage director, and film director.

 A resourceful writer, he authored numerous popular plays and produced opera librettos for most of the major Italian composers of the early twentieth century,
including the librettos for Giacomo Puccini's "Suor Angelica" and "Gianni Schicchi".
</item 15>

<item 16>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 16>

<item 17>
Barbara Frittoli
Barbara Frittoli (born 19 April 1967) is an Italian operatic soprano who has sung leading roles in opera houses throughout Europe and in the United States.

 She was born in Milan and graduated from the Milan Conservatory.

 She made her Metropolitan Opera debut in 1995 as Micaela in "Carmen" and has gone on to sing in over 80 performances there including Donna Elvira in "Don
Giovanni", Fiordiligi in "Così fan tutte", Angelica in "Suor Angelica", Desdemona in "Otello", the title role in "Luisa Miller", Amelia in "Simon Boccanegra",
Vitellia in "La clemenza di Tito" and Alicia Ford in "Falstaff".
</item 17>

<item 18>
Lucrezia Borgia (play)
Lucrezia Borgia (French: "Lucrèce Borgia" ) is an 1833 play by the French writer Victor Hugo.

 It is a historical work portraying the Renaissance-era Italian aristocrat Lucrezia Borgia.

 The play (along with "Angelo, Tyrant of Padua") is believed to have been a major influence on Oscar Wilde's "The Duchess of Padua" (1891).
</item 18>

<item 19>
Agrippina (opera)
Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.

 Composed for the 1709–10 Venice "Carnevale" season, the opera tells the story of Agrippina, the mother of Nero, as she plots the downfall of the Roman Emperor
Claudius and the installation of her son as emperor.

 Grimani's libretto, considered one of the best that Handel set, is an "anti-heroic satirical comedy", full of topical political allusions.

 Some analysts believe that it reflects Grimani's political and diplomatic rivalry with Pope Clement XI.
</item 19>

<item 20>
Lucrezia Borgia (opera)
Lucrezia Borgia is a melodramatic opera in a prologue and two acts by Gaetano Donizetti.

 Felice Romani wrote the Italian libretto after the play "Lucrezia Borgia" by Victor Hugo, in its turn after the legend of Lucrezia Borgia.

 "Lucrezia Borgia" was first performed on 26 December 1833 at La Scala, Milan.
</item 20>
=== END ITEM id=22ac87c6628e13cd ===

=== ITEM id=6829296debba7a0f ===
Gold sentences and facts:
Sentence 0:  It is the fourth and final film in the original "Superman" film series, and the first film in that series not to be produced by Alexander and Ilya Salkind, but rather by Golan-Globus' Cannon Films, in association with Warner Bros. Gene Hackman returned as Lex Luthor, who creates an evil solar-powered version of Superman called Nuclear Man.
  Fact 0.0: The film is the fourth and final film in the original Superman film series.
  Fact 0.1: The film is the first film in the original Superman series not produced by Alexander and Ilya Salkind.
  Fact 0.2: The film was produced by Golan-Globus' Cannon Films.
  Fact 0.3: The film was produced in association with Warner Bros.
  Fact 0.4: Gene Hackman returned as Lex Luthor in the film.
  Fact 0.5: Lex Luthor creates an evil solar-powered version of Superman called Nuclear Man.
Sentence 1: Eugene Allen "Gene" Hackman (born January 30, 1930) is a retired American actor and novelist.
  Fact 1.0: Eugene Allen 'Gene' Hackman was born on January 30, 1930.
  Fact 1.1: Gene Hackman is a retired American actor.
  Fact 1.2: Gene Hackman is a retired American novelist.

Retrieved items:
<item 1>
H. Donald Wilson
Henry Donald Wilson (Nov. 21, 1923 - November 12, 2006), generally referred to as H. Donald Wilson was a database pioneer and entrepreneur.

 He was also the first president and one of the principal creators of the Lexis legal information system, and Nexis.

 An attorney by training who became an information industry innovator and a venture capital consultant to numerous businesses, Mr. Wilson was also an
internationalist and a conservationist.

 At the time of his death, he was chairman of Lessac Technologies Inc., a text-to-voice software venture based on nearly fifty years of partnership with Arthur
Lessac.
</item 1>

<item 2>
Eric Brown (actor)
Eric Brown (born December 17, 1964) is a former American film and television actor.

 Brown is best known for his role as Phillip Fillmore in the 1981 coming of age film "Private Lessons" and as Vinton "Buzz" Harper, Jr. in the NBC version of
the American sitcom "Mama's Family".
</item 2>

<item 3>
Superman IV: The Quest for Peace
Superman IV: The Quest for Peace is a 1987 American superhero film directed by Sidney J. Furie, based on the DC Comics character Superman.

 It is the fourth and final film in the original "Superman" film series, and the first film in that series not to be produced by Alexander and Ilya Salkind, but
rather by Golan-Globus' Cannon Films, in association with Warner Bros. Gene Hackman returned as Lex Luthor, who creates an evil solar-powered version of
Superman called Nuclear Man.
</item 3>

<item 4>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 4>

<item 5>
Batman v Superman: Dawn of Justice
Batman v Superman: Dawn of Justice is a 2016 American superhero film featuring the DC Comics characters Batman and Superman.

 Directed by Zack Snyder and distributed by Warner Bros.

 Pictures, the film is the second installment in the DC Extended Universe (DCEU) following 2013's "Man of Steel".

 It was written by Chris Terrio and David S. Goyer, and features an ensemble cast that includes Ben Affleck, Henry Cavill, Amy Adams, Jesse Eisenberg, Diane
Lane, Laurence Fishburne, Jeremy Irons, Holly Hunter and Gal Gadot.

 "Batman v Superman: Dawn of Justice" is the first live-action film to feature Batman and Superman together, as well as the first live-action cinematic
portrayal of Wonder Woman, Aquaman, Flash and Cyborg.

 In the film, criminal mastermind Lex Luthor manipulates Batman into a preemptive battle with Superman, whom Luthor is obsessed with defeating.
</item 5>

<item 6>
Lex Luthor (Smallville)
Lex Luthor is a fictional character from the television series "Smallville".

 He was a series regular from the pilot episode until the season seven finale, and has been played continuously by Michael Rosenbaum, with various actors
portraying the character as a child throughout the series.

 The character of Lex Luthor, first created for comic books by Jerry Siegel and Joe Shuster in 1940 as nemesis of Superman, was adapted to television in 2001 by
Alfred Gough and Miles Millar—this is only the third time the character has been adapted to a live action television series.

 The character has also appeared in various literature based on the "Smallville" television series, none of which directly continues from or into the television
episodes.
</item 6>

<item 7>
Ian Schneider
Ian Schneider (born October 3, 1992), is an independent American film director and screenwriter.
</item 7>

<item 8>
Chao-Li Chi
Chao-Li Chi (; April 5, 1927 – October 16, 2010) was a Shanxi-born actor and dancer who worked extensively in American television, including his best known role
as Chao-Li, the faithful majordomo and chauffeur of Jane Wyman's character in "Falcon Crest".

 Additionally, his film credits include "Big Trouble in Little China", "The Joy Luck Club", "The Nutty Professor", "Wedding Crashers" and "The Prestige".

 He was featured in the short film by Maya Deren, "Meditation on Violence", in 1948.
</item 8>

<item 9>
It's Superman!
It's Superman!

 is a novel by Tom De Haven based on the comic book superhero Superman.

 It was released on September 15, 2005 in hardcover and August 29, 2006 in paperback.

 The premise tells the tale of Clark Kent's beginnings into becoming Superman, set in the 1930s, where Clark befriends a wrongly convicted photographer named
Willi Berg, and is then taken from Kansas to Hollywood and finally in New York where he meets Lois Lane, fights Lex Luthor, as he debuts in his superhero
persona.

 Despite the setting, this is not about the Golden Age Superman also known as the Superman of Earth-2; as Perry White, the Daily Planet, Lex Luthor's position
and his trademark powers (including flight) are not part of that alternate Earth.

 Rather, it's a Superman period piece set in the 1930s.
</item 9>

<item 10>
Elmer Clifton
Elmer Clifton (March 14, 1890 – October 15, 1949) was an American writer, director and actor from the early silent days.

 A collaborator of D.W. Griffith, he appeared in "The Birth of a Nation" (1915) and "Intolerance" (1916) before giving up acting in 1917 to concentrate on work
behind the camera, with Griffith and Joseph Henabery as his mentors.

 His first feature-length solo effort as a director was "The Flame of Youth" with Jack Mulhall.
</item 10>

<item 11>
Lex Luthor: Man of Steel
Lex Luthor: Man of Steel (later collected as simply Luthor) is a five-issue monthly American comic book limited series written by Brian Azzarello and
illustrated by Lee Bermejo, which features Superman's nemesis Lex Luthor as the protagonist.
</item 11>

<item 12>
Lyle Alzado
Lyle Martin Alzado (April 3, 1949 – May 14, 1992) was a professional American football defensive end of the National Football League famous for his intense and
intimidating style of play.
</item 12>

<item 13>
Alternative versions of Lex Luthor
The fictional character Lex Luthor has appeared in a number of media, always as the archenemy of Superman.

 Each version of the work typically establishes its own continuity, and sometimes introduces parallel universes, to the point where distinct differences in the
portrayal of the character can be identified.

 In addition, the DC Universe has been rewritten a number of times, establishing additional versions of the character.

 This article details and lists various versions of Lex Luthor depicted in works including DC Comics "Multiverse", "Elseworlds", television and film.
</item 13>

<item 14>
Fearless Frank
Fearless Frank is a 1967 film directed by Philip Kaufman.

 It is notable as the film debut of Jon Voight.

 Voight plays a murdered drifter who gets reanimated and turned into a superhero by a scientist (Severn Darden).

 Other notable cast members include "The Man With the Golden Arm" author Nelson Algren as a mobster named Needles, and "Word Jazz" vocal artist Ken Nordine as
the narrator, credited as "The Stranger."
</item 14>

<item 15>
Tom Clancy
Thomas Leo "Tom" Clancy Jr. (April 12, 1947 – October 1, 2013) was an American novelist best known for his technically detailed espionage and military-science
story lines set during and after the Cold War.

 Seventeen of his novels were bestsellers, and more than 100 million copies of his books are in print.

 His name was also used on movie scripts written by ghost writers, nonfiction books on military subjects, and video games.

 He was a part-owner of the Baltimore Orioles and vice-chairman of their community activities and public affairs committees.
</item 15>

<item 16>
Lionel Luthor
Lionel Luthor is a fictional character portrayed by John Glover in the television series "Smallville".

 The character was initially a recurring guest in season one, and became a series regular in season two and continued until being written out of the show in
season seven.

 The character returned to the show in season ten again as a recurring guest role as a parallel universe (Earth-2) version of the character.

 In "Smallville", Lionel Luthor is the father of Lex Luthor (Michael Rosenbaum), and founder and CEO of LuthorCorp.

 Lex Luthor's father was first introduced in "Superman" comics by Jerry Siegel in 1961 and has since appeared in other Superman-related media under different
names.

 "Smallville" is the first appearance in which the character has been an intricate part of a Superman adaptation.

 Series developers Alfred Gough and Miles Millar created Lionel Luthor for "Smallville" to provide an antithesis to the parenting style of Jonathan Kent (John
Schneider) and Martha Kent (Annette O'Toole).
</item 16>

<item 17>
Superman: A Tale of Five Cities
Superman og Fredsbomben (translation: Superman and the Peace Bomb) or Superman: A Tale of Five Cities is a large prestige format 48-page graphic novel published
by Danish publisher Interpresse in 1990.

 In celebration of Superman's 50th anniversary in 1988, DC Comics incentived overseas publishers to produce an original story with the Man of Steel.

 Only the Interpresse editors from Denmark attended the call, comic book translator and writer Niels Søndergaard wrote the story featuring Clark Kent and Lois
Lane in a cold war adventure where Superman needs to devise a Lex Luthor plan to control all Nuclear Bombs in Europe.

 The storyline presents the Man of Steel visiting five capitals from northern Europe and Scandinavia: Amsterdam, Copenhagen, Oslo, Stockholm and Helsinki.

 The art and colors are provided by Teddy Kristiansen and the lettering by Rebecca Løwe.

 It was dedicated to danish editors Henning Kure and Ove Høyer, pioneers of the super-heroes comics in Denmark.
</item 17>

<item 18>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 18>

<item 19>
Superman Returns
Superman Returns is a 2006 American superhero film directed and produced by Bryan Singer.

 It is based on the DC Comics character Superman and serves as an homage sequel to the motion pictures "Superman" (1978) and "Superman II" (1980), while
ignoring the events of "Superman III" (1983) and "" (1987).

 The film stars Brandon Routh as Clark Kent/Superman, Kate Bosworth as Lois Lane, Kevin Spacey as Lex Luthor, with James Marsden, Frank Langella, and Parker
Posey.

 The film tells the story of the title character returning to Earth after a five-year absence.

 He finds that his love interest Lois Lane has moved on with her life, and that his archenemy Lex Luthor is plotting a scheme that will destroy Superman and the
world.
</item 19>

<item 20>
The entries cover DC stories and adaptations centered on Batman, Superman, and Lex Luthor. The 2017 animated *Batman vs. Two-Face* reunites Adam West, Burt
Ward, and Julie Newmar in their 1960s TV roles. Dennis O’Neil and Dick Giordano’s *The Man Who Falls* traces Bruce Wayne’s origins and influenced *Batman
Begins*. Superman works include *Superman IV*, *Superman Returns*, Tom De Haven’s 1930
</item 20>
=== END ITEM id=6829296debba7a0f ===
