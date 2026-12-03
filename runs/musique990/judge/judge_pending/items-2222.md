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

=== ITEM id=de842c6eb160f9ec ===
Gold sentences and facts:
Sentence 0: Although PCH advertises its sweepstakes along with magazine subscriptions, no purchase is necessary to enter or win. In 1995, PCH began the tradition of announcing winners of its $10 million prize just after the Super Bowl. As of 2012, $225 million in prizes have been distributed. Some of its larger prizes are for $5,000 a week for life, or $10 million. Prizes can also range from $1 Amazon gift cards to $2,500, $1 million or $3 million. The larger cash prizes are paid in installments, typically with a balloon payment at 30 years, reducing the present value of prizes to much less than their nominal values.
  Fact 0.0: PCH advertises its sweepstakes along with magazine subscriptions.
  Fact 0.1: No purchase is necessary to enter or win PCH's sweepstakes.
  Fact 0.2: In 1995, PCH began the tradition of announcing winners of its $10 million prize just after the Super Bowl.
  Fact 0.3: As of 2012, $225 million in prizes have been distributed by PCH.
  Fact 0.4: Some of PCH's larger prizes are for $5,000 a week for life, or $10 million.
  Fact 0.5: PCH prizes can range from $1 Amazon gift cards to $2,500, $1 million or $3 million.
  Fact 0.6: PCH's larger cash prizes are paid in installments, typically with a balloon payment at 30 years.
  Fact 0.7: Paying PCH's larger cash prizes in installments reduces the present value of the prizes to much less than their nominal values.
Sentence 1: The NFL does not pay the halftime show performers an appearance fee, though it covers all expenses for the performers and their entourage of band members management, technical crew, security personnel, family, and friends. Super Bowl XXVII halftime show with Michael Jackson provided an exception, as the NFL and Frito - Lay agreed to make a donation and provide commercial time for Jackson's Heal the World Foundation. According to Nielsen SoundScan data, the halftime performers regularly experience significant spikes in weekly album sales and paid digital downloads due to the exposure. For Super Bowl XLIX, it was reported by the Wall Street Journal that league officials asked representatives of potential acts if they would be willing to provide financial compensation to the NFL in exchange for their appearance, in the form of either an up - front fee, or a cut of revenue from concert performances made after the Super Bowl. While these reports were denied by an NFL spokeswoman, the request had, according to the Journal, received a ``chilly ''response from those involved.
  Fact 1.0: The NFL does not pay halftime show performers an appearance fee.
  Fact 1.1: The NFL covers all expenses for halftime show performers and their entourage of band members, management, technical crew, security personnel, family, and friends.
  Fact 1.2: The Super Bowl XXVII halftime show with Michael Jackson was an exception to the NFL not paying an appearance fee.
  Fact 1.3: For the Super Bowl XXVII halftime show with Michael Jackson, the NFL and Frito-Lay agreed to make a donation and provide commercial time for Jackson's Heal the World Foundation.
  Fact 1.4: According to Nielsen SoundScan data, halftime performers regularly experience significant spikes in weekly album sales and paid digital downloads due to the exposure.
  Fact 1.5: For Super Bowl XLIX, the Wall Street Journal reported that league officials asked representatives of potential acts if they would provide financial compensation to the NFL in exchange for their appearance.
  Fact 1.6: The compensation could take the form of either an up-front fee or a cut of revenue from concert performances made after the Super Bowl.
  Fact 1.7: An NFL spokeswoman denied these reports.
  Fact 1.8: According to the Journal, the request received a 'chilly' response from those involved.
Sentence 2: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 2.0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console developed and manufactured by Nintendo.
  Fact 2.1: The Family Computer (also known as Famicom and abbreviated as FC) was initially released in Japan on July 15, 1983.
  Fact 2.2: The Family Computer was later released in North America during 1985, in Europe during 1986, and in Australia in 1987.
  Fact 2.3: In South Korea, the Nintendo Entertainment System was known as the Hyundai Comboy and was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 2.4: The Nintendo Entertainment System was succeeded by the Super Nintendo Entertainment System.
Sentence 3: NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
  Fact 3.0: NFL is a 1989 football video game.
  Fact 3.1: NFL was developed by Atlus.
  Fact 3.2: NFL was published by LJN exclusively for the Nintendo Entertainment System.

Retrieved items:
<item 1>
Premier League
Premier League Founded 20 February 1992 Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number of teams 20 Level on pyramid
Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA Champions League UEFA Europa League
Current champions Chelsea (5th title) (2016 -- 17) Most championships Manchester United (13 titles) TV partners Sky Sports and BT Sport (live matches) Sky
Sports and BBC (highlights) Website premierleague.com 2017 -- 18 Premier League
</item 1>

<item 2>
Traffic Department 2192
Traffic Department 2192 is a top down shooter game for IBM PC, developed by P-Squared Productions and released in 1994 by Safari Software and distributed by
Epic MegaGames. The full game contains three episodes (Alpha, Beta, Gamma), each with twenty missions, in which the player pilots a "hoverskid" about a war-torn
city to complete certain mission objectives. The game was released as freeware under the Creative Commons License CC BY-ND 3.0 in 2007.
</item 2>

<item 3>
NBA Jam 2002
NBA Jam 2002 is a sports Game Boy Advance game made by Acclaim Entertainment as licensed basketball simulation for the 2002-2003 NBA season. It was the
follow-up to "NBA Jam 2001" and was the last game in the "NBA Jam" series to mention a year in its title.
</item 3>

<item 4>
Broforce
Broforce is a side-scrolling run-and-gun platform video game developed by Free Lives and published by Devolver Digital. Development began in April 2012 as a
game jam entry and continued with developer and popular support, existing as an Early Access game. The game was released on 15 October 2015 for Microsoft
Windows and OS X, and Linux port followed two days later. A PlayStation 4 version was released on 1 March 2016 and a Nintendo Switch port was released on 6
September 2018.
</item 4>

<item 5>
Little League World Series
The Little League Baseball World Series is an annual baseball tournament in the eastern United States for children aged 11 to 13 years old. Originally called
the National Little League Tournament, it was later renamed for the World Series in Major League Baseball. The Series was first held 70 years ago in 1947 and is
held every August in South Williamsport, Pennsylvania. (Although the postal address of the organization is in Williamsport, the Series itself is played at
Howard J. Lamade Stadium and Volunteer Stadium at the Little League headquarters complex in South Williamsport.)
</item 5>

<item 6>
Super Smash Bros.
The gameplay objective differs from that of traditional fighters by aiming to knock opponents off of the stage instead of depleting life bars. The original
Super Smash Bros., released in 1999 for the Nintendo 64, had a small budget and was originally a Japan - only release, but its domestic success led to a
worldwide release. The series achieved even greater success with the release of Super Smash Bros. Melee, which was released in 2001 for the GameCube and became
the best - selling game on that system. A third installment, Super Smash Bros. Brawl, was released in 2008 for the Wii. Although HAL Laboratory has been the
developer of the first two titles, the third game was developed through the collaboration of several companies. The fourth and fifth installments, Super Smash
Bros. for Nintendo 3DS and Wii U, were released in 2014 for the Nintendo 3DS and Wii U, respectively. The 3DS installment was the first series title to be
released on a handheld platform.
</item 6>

<item 7>
Xbox One system software
The Xbox One system software, sometimes called the Xbox OS, is the operating system for the eighth-generation home video game console, Xbox One. It is a
Microsoft Windows-based operating system using the Hyper-V virtual machine monitor and contains separate operating systems for games and applications that can
run on the console. It is located on the internal HDD for day-to-day usage, while also being duplicated on the internal NAND storage of the console for recovery
purposes and factory reset functionality.
</item 7>

<item 8>
IPod
Video games are playable on various versions of iPods. The original iPod had the game Brick (originally invented by Apple's co-founder Steve Wozniak) included
as an easter egg hidden feature; later firmware versions added it as a menu option. Later revisions of the iPod added three more games: Parachute, Solitaire,
and Music Quiz.
</item 8>

<item 9>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 9>

<item 10>
Dracula Unleashed
Dracula Unleashed is a 1993 video game created by ICOM Simulations and published by Viacom New Media for the Sega CD, Apple Macintosh and DOS platforms.
</item 10>

<item 11>
PGA Tour on ABC
PGA Tour on ABC is the "de facto" branding used for telecasts of the main professional golf tournaments of the PGA Tour on the American Broadcasting Company
(ABC) television network in the United States. ABC broadcast the PGA Tour from 1966 to 2006. From 1962 to 2009, ABC served as the broadcast home of The Open
Championship. The British Open on ABC was the longest-running entertainment program in ABC's history and the last-surviving ABC program to debut in the "circle
a" era. ABC also held the broadcast rights of the US Open from 1966 through 1994. and the PGA Championship from 1965 until 1990.
</item 11>

<item 12>
PDQ (game show)
PDQ and Baffle are American television game shows created by Heatter-Quigley Productions. Both shows' objective was to guess a given word or phrase in the
shortest amount of time with the fewest letters given as possible.
</item 12>

<item 13>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 13>

<item 14>
Star Trek: Birth of the Federation
Star Trek: Birth of the Federation (also known as Star Trek: The Next Generation: Birth of the Federation and Birth of the Federation) is a 4X turn-based
strategy video game developed by MicroProse and published by Hasbro Interactive. The game was initially released on May 25, 1999 for Windows personal computers.
</item 14>

<item 15>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 15>

<item 16>
Super Bowl XLVII halftime show
The Super Bowl XLVII halftime show occurred on February 3, 2013 at the Mercedes - Benz Superdome in New Orleans as part of Super Bowl XLVII and featured
American entertainer Beyoncé with special guests Kelly Rowland and Michelle Williams from Destiny's Child. The show was produced by Ricky Kirshner and directed
by Hamish Hamilton. It received acclaim from music critics who commented that Beyoncé once more proved her abilities during live performances. It became the
then second most watched show in Super Bowl history by garnering 110.8 million viewers. The performance, and the stadium blackout that followed, generated more
than 299,000 tweets per minute, making it the then second most tweeted moment in the history of Twitter. This would be the first Pepsi sponsored halftime show
since Prince's performance in Super Bowl XLI.
</item 16>

<item 17>
Instant replay in Major League Baseball
MLB was the last of the four major North American professional sports leagues to implement an instant replay review system. Instant replay review was first
implemented during the 2008 season. Under that system, only the umpire crew chief could initiate a review, and one or more members of the umpiring crew would
review the video at the stadium and render the decision to uphold or overturn the call. Only boundary home run calls could be reviewed, either if the initial
call was a home run but might not have been (e.g., spectator interference or a foul ball near the foul pole) or if the initial call was not a home run but might
have been (e.g., the ball hit an object such as a railing beyond the outfield wall and then bounced back onto the field).
</item 17>

<item 18>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 18>

<item 19>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 19>

<item 20>
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 20>

<item 21>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series, it was played between
October 24 and November 1. The series was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL)
champion Houston Astros. It was sponsored by the Internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 21>

<item 22>
Cinematronics
About 1987, Cinematronics was acquired by Tradewest and renamed the Leland Corporation and continued to make arcade and PC game software. Tradewest was bought
out by WMS in 1994 to become their console division.
</item 22>

<item 23>
Raving Rabbids: Alive & Kicking
Raving Rabbids: Alive & Kicking, known as "Rabbids: Fuori di schermo" in Italy, is a party video game developed by Ubisoft Milan and published on November 3,
2011 in Australia, November 4, 2011 in Europe and November 8, 2011 in North America for the Xbox 360. This is the sixth game from the "Raving Rabbids" games
franchise and it is the first Rabbids game not released on a Nintendo platform. The game was exclusively developed for the Kinect and consists of mini-games
with up to 4 players.
</item 23>

<item 24>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 24>

<item 25>
2012–13 Premier League
The 2012–13 Premier League (known as the Barclays Premier League for sponsorship reasons) was the 21st season of the Premier League, the English professional
league for association football clubs, since its establishment in 1992. The fixture schedule was released on 18 June 2012. The season began on 18 August 2012
and ended on 19 May 2013.
</item 25>

<item 26>
Tetrisphere
Tetrisphere is a falling block puzzle video game for the Nintendo 64 (N64) console. Developed by Canadian company H2O Entertainment, a nearly complete version
of the game was originally slated for release on the Atari Jaguar in early 1995. After Nintendo obtained its publishing rights, "Tetrisphere" was reworked for
the N64 and released on the platform in North America on August 11, 1997, and the PAL regions in February 1998.
</item 26>

<item 27>
Indian Premier League
Indian Premier League (IPL) Official IPL logo Countries India Administrator BCCI Format Twenty20 First tournament 2008 Last tournament 2017 Next tournament 2018
Tournament format Double round - robin league and Playoffs Number of teams 8 Current champion Mumbai Indians (3rd title) Most successful Mumbai Indians (3
titles) Most runs Suresh Raina (4658) Most wickets Lasith Malinga (154) TV List of broadcasters Website iplt20.com 2018 IPL season
</item 27>

<item 28>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 28>

<item 29>
Warlocked
Warlocked is a real-time strategy video game developed by Bits Studios and published by Nintendo for the Game Boy Color. Critical reception towards the game was
positive, it received a score of 86% on review aggregation website GameRankings. IGN named the game as the Best Game Boy Strategy game of 2000, and would later
list the game as one they would like to see on a hypothetical Virtual Console platform for the Nintendo DSi, owing partially due to its real-time strategy
interface. A sequel to the game, titled "Wizards", was in development for the Game Boy Advance, but was cancelled due to the lack of a publisher.
</item 29>

<item 30>
Caesars Palace 2000
Caesars Palace 2000 is a gambling simulation video game developed by Runecraft and published by Interplay Entertainment. It was released in North America and
Europe in June 2000 for the PlayStation, Dreamcast and Microsoft Windows' PCs. It is named after the famous Caesars Palace luxury hotel and casino on the Las
Vegas Strip in Las Vegas, Nevada.
</item 30>

<item 31>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 31>

<item 32>
WWE 2K18
WWE 2K18 is a professional wrestling video game developed in a collaboration between Yuke's and Visual Concepts and published by 2K Sports. It is the nineteenth
installment in the WWE game series (fifth under the WWE 2K banner), serving as the following from their previous game WWE 2K17 (released in 2016). It was
released worldwide for Microsoft Windows, PlayStation 4 and Xbox One on October 17, 2017, with the Nintendo Switch version on December 6, 2017. This release
marks the return to Nintendo Platforms since WWE '13, as the first title in the series to be released on that platform. WWE 2K18 is the first video game in the
series to only be on eighth generation hardware and also first in the series released on PC alongside its console counterparts.
</item 32>

<item 33>
NHL on ABC
The NHL on ABC is the branding formerly used for broadcasts of National Hockey League (NHL) games televised on the American Broadcasting Company (ABC) in the
United States. The network first broadcast NHL games during the 1992–93 season under a time-buy agreement with ESPN; ABC resumed regular season game telecasts
on February 6, 2000, as part of a joint contract with ESPN that also gave ABC the rights to select games from each round of the Stanley Cup playoffs.
</item 33>

<item 34>
Parental Advisory
The Parental Advisory label (abbreviated PAL) is a warning label first introduced by the Recording Industry Association of America (RIAA) in 1985 and later
adopted by the British Phonographic Industry (BPI) in 2011. It is placed on audio recordings in recognition of excessive profanities or inappropriate
references, with the intention of alerting parents of potentially unsuitable material for younger children. The label was first affixed on physical 33 1 / 3 rpm
records, compact discs and cassette tapes, and it has been included on digital listings offered by online music stores to accommodate the growing popularity of
the latter platform.
</item 34>

<item 35>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 35>

<item 36>
Super Bowl LV
Super Bowl LV, the 55th Super Bowl and the 51st modern - era National Football League (NFL) championship game, will decide the league champion for the 2020
season. The game is scheduled to be played on February 7, 2021 in Tampa, Florida (with the exact date pending potential changes to the NFL calendar). This will
be the fifth Super Bowl hosted by the Tampa area, with the last one being Super Bowl XLIII in 2009, and the third one held at Raymond James Stadium. The game
will be televised nationally by NBC. It will be the third time that the Super Bowl is in the same state in back to back years with Super Bowl LIV taking place
at Hard Rock Stadium in Miami Gardens, Florida.
</item 36>

<item 37>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 37>

<item 38>
Publishers Clearing House
Although PCH advertises its sweepstakes along with magazine subscriptions, no purchase is necessary to enter or win. In 1995, PCH began the tradition of
announcing winners of its $10 million prize just after the Super Bowl. As of 2012, $225 million in prizes have been distributed. Some of its larger prizes are
for $5,000 a week for life, or $10 million. Prizes can also range from $1 Amazon gift cards to $2,500, $1 million or $3 million. The larger cash prizes are paid
in installments, typically with a balloon payment at 30 years, reducing the present value of prizes to much less than their nominal values.
</item 38>

<item 39>
PlayerUnknown's Battlegrounds
Following the Chinese publication deal for the Windows version, Tencent Games and PUBG Corporation additionally announced that they were planning on releasing
two mobile versions based on the game in the country. The first, PUBG: Exhilarating Battlefield, is an abridged version of the original game, and was developed
by Lightspeed & Quantum Studio, an internal division of Tencent Games. The second, PUBG: Army Attack, includes more arcade - style elements, including action
taking place on warships, and was developed by Tencent's Timi Studio. Both versions are free - to - play, and were released for Android and iOS devices on
February 9, 2018. The games had a combined total of 75 million pre-registrations, and ranked first and second on the Chinese iOS download charts at launch.
Following a soft launch in Canada, an English version of Exhilarating Battlefield known as PUBG Mobile, was released worldwide on March 19, 2018.
</item 39>

<item 40>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 40>

<item 41>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 41>

<item 42>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 42>

<item 43>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 43>

<item 44>
IPod
The games are in the form of .ipg files, which are actually .zip archives in disguise[citation needed]. When unzipped, they reveal executable files along with
common audio and image files, leading to the possibility of third party games. Apple has not publicly released a software development kit (SDK) for
iPod-specific development. Apps produced with the iPhone SDK are compatible only with the iOS on the iPod Touch and iPhone, which cannot run clickwheel-based
games.
</item 44>

<item 45>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 45>

<item 46>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 46>

<item 47>
Lords of the Fallen
Lords of the Fallen is an action role-playing video game developed by Deck13 Interactive and CI Games. It was released in October 2014 for PlayStation 4, Xbox
One, and Microsoft Windows. A mobile version of the game, which features one-to-one swipe combat controls, was released on February 9, 2017 for iOS and Android,
as a paid game with in-app purchases.
</item 47>

<item 48>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 48>

<item 49>
Bigfoot (video game)
Bigfoot is a racing video game released in July 1990 for the Nintendo Entertainment System. It was developed by Beam Software and published by Acclaim. The game
was advertised by the legendary monster truck of the same name in the cartoon segment of the 1990 television show, "Video Power", titled "The Power Team". The
show also often used sound effects for the actions of not only Bigfoot, but others as well.
</item 49>

<item 50>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 50>

<item 51>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 51>

<item 52>
Celeste (video game)
The game will eventually receive a limited collector's edition. Thorson stated that he plans to release a set of "farewell levels" for Celeste some time in
2019.
</item 52>

<item 53>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 53>

<item 54>
Premier League
The Premier League is particularly popular in Asia, where it is the most widely distributed sports programme. In Australia, Fox Sports broadcasts almost all of
the season's 380 matches live, and Foxtel gives subscribers the option of selecting which Saturday 3pm match to watch. In India, the matches are broadcast live
on STAR Sports. In China, the broadcast rights were awarded to Super Sports in a six-year agreement that began in the 2013–14 season. As of the 2013–14 season,
Canadian broadcast rights to the Premier League are jointly owned by Sportsnet and TSN, with both rival networks holding rights to 190 matches per season.
</item 54>

<item 55>
Premier League
The Football Association Premier League Ltd (FAPL) is operated as a corporation and is owned by the 20 member clubs. Each club is a shareholder, with one vote
each on issues such as rule changes and contracts. The clubs elect a chairman, chief executive, and board of directors to oversee the daily operations of the
league. The Football Association is not directly involved in the day - to - day operations of the Premier League, but has veto power as a special shareholder
during the election of the chairman and chief executive and when new rules are adopted by the league.
</item 55>

<item 56>
Stunt Race FX
Stunt Race FX, known in Japan as , is a cartoon-style, 3D-racing video game developed by Nintendo EAD with the assistance of Argonaut Software and published by
Nintendo for the Super NES. It was the second game to use the 3D-centric Super FX powered GSU-1.
</item 56>

<item 57>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 57>

<item 58>
Bottom of the 9th '99
Baltimore Orioles center fielder Brady Anderson is featured on the cover. "Bottom of the 9th '99" does not have a Major League Baseball license, but it is
endorsed by the Major League Baseball Players Association. This game has the 1998 opening day rosters with over 700 players. This game has six playing modes:
exhibition, season, training, trade, statistics, and scenario mode.
</item 58>

<item 59>
Electronic Super Joy
Electronic Super Joy is a platform video game created by Michael Todd. The game is available for Microsoft Windows, OS X, Linux, Nintendo Wii U, PlayStation 4
and Xbox One. A PlayStation Vita release was planned, but later cancelled. The developers have announced plans to publish it on iOS and Android.
</item 59>

<item 60>
Beach Head 2000
Beach Head 2000 is a first-person shooter game developed by Digital Fusion. It was originally released by WizardWorks for Microsoft Windows and MacSoft for Mac
OS as a "value-priced" release. A loose remake of the 1983 computer game "Beach Head", it shared a similar premise, as players defend a beach against attack
utilizing a variety of weapons. A version of the game was also produced for video arcades by Tsunami Visual Technologies, available in various motion simulation
cabinets and Digital Fusion continues to sell the Windows version as a download via its website.
</item 60>

<item 61>
Super Bowl XXXII
Super Bowl XXXII was an American football game played between the National Football Conference (NFC) champion Green Bay Packers (who were defending their Super
Bowl XXXI championship) and the American Football Conference (AFC) champion Denver Broncos to decide the National Football League (NFL) champion for the 1997
season. The Broncos defeated the Packers by the score of 31–24. The game was played on January 25, 1998 at Qualcomm Stadium in San Diego, California, the second
time that the Super Bowl was held in that city. Super Bowl XXXII also made Qualcomm Stadium the only stadium in history to have the Super Bowl and the World
Series in the same year.
</item 61>

<item 62>
Battle Clash
Battle Clash is a mecha-themed light gun shooting game produced by Nintendo and Intelligent Systems and released for the Super Nintendo Entertainment System in
1992. The game supports the Super Nintendo's light gun, the Super Scope. It was followed by "" during the following year.
</item 62>

<item 63>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 63>

<item 64>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 64>

<item 65>
Pokémon Trading Card Game
The Pokémon Trading Card Game (ポケモンカードゲーム, Pokemon Kādo Gēmu, ``Pokémon Card Game ''), abbreviated to PTCG or Pokémon TCG, is a collectible card game, based on
the Pokémon video game series, first published in October 1996 by Media Factory in Japan. In the US, it was initially published by Wizards of the Coast;
Nintendo eventually took over publishing the card game alongside the video games in June 2003.
</item 65>

<item 66>
List of Super Bowl halftime shows
The NFL does not pay the halftime show performers an appearance fee, though it covers all expenses for the performers and their entourage of band members
management, technical crew, security personnel, family, and friends. Super Bowl XXVII halftime show with Michael Jackson provided an exception, as the NFL and
Frito - Lay agreed to make a donation and provide commercial time for Jackson's Heal the World Foundation. According to Nielsen SoundScan data, the halftime
performers regularly experience significant spikes in weekly album sales and paid digital downloads due to the exposure. For Super Bowl XLIX, it was reported by
the Wall Street Journal that league officials asked representatives of potential acts if they would be willing to provide financial compensation to the NFL in
exchange for their appearance, in the form of either an up - front fee, or a cut of revenue from concert performances made after the Super Bowl. While these
reports were denied by an NFL spokeswoman, the request had, according to the Journal, received a ``chilly ''response from those involved.
</item 66>

<item 67>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 67>

<item 68>
PocketStation
The PocketStation is a Memory Card peripheral by Sony Computer Entertainment for the PlayStation home video game console. Categorized by Sony as a combination
of a Memory Card and a miniature personal digital assistant, the device features a monochrome liquid crystal display (LCD), infrared communication capability, a
real-time clock, built-in flash memory, and sound capability. To use the device's memory card functionality, it must be connected to a PlayStation through a
memory card slot. It was released exclusively in Japan on January 23, 1999.
</item 68>

<item 69>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 69>

<item 70>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 70>

<item 71>
Big Brother 19 (American season)
Following Mark's eviction, the HouseGuests were splattered in the Everyone's A Wiener Head of Household competition. In this competition, HouseGuests must brace
themselves with handholds and footholds inside their hot dog bun. The last HouseGuest standing will be the new Head of Household. Jason was the winner. For
being the first two people to drop in the Head of Household competition, Kevin and Matt became Have - Nots for the week. On Day 66, the Tree of Temptation
turned red. However, nobody accepted the temptation. On Day 66, Jason nominated Matt and Raven, with Matt as the target. On Day 67, Jason, Matt, Raven, Josh,
Paul, and Kevin went on the lookout in the Hide and Go Veto Power of Veto competition. In this competition, HouseGuests had three minutes to individually hide
their locked veto card in the House. Then, one at a time, HouseGuests entered the House and had one minute to attempt to find a veto card.
</item 71>

<item 72>
Drac's Night Out
Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo
Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
</item 72>

<item 73>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 73>

<item 74>
Groove Games
Groove Games was a Canadian developer and publisher of video game. Established in 2001, Groove Games had published more than 20 retail game titles on the PC,
Xbox, and PlayStation 2 platforms.
</item 74>

<item 75>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series was played between October
24 and November 1. It was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL) champion
Houston Astros. It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 75>

<item 76>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 76>

<item 77>
Official game (baseball)
Since most professional baseball games are nine innings long, the fifth inning is used as the threshold for an official game. If the visiting team is leading,
or the game is tied, the end of the fifth inning marks this point. If the home team (which bats last) is already ahead in the score, and theoretically would not
need its half of the fifth inning, then 41⁄2 innings (i.e., the middle of the fifth) is considered an official game. The game is also considered official if the
home team scores to take the lead in the bottom of the fifth inning, since the game would end immediately if the same thing happened in the ninth.
</item 77>

<item 78>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 78>

<item 79>
2000–01 WPHL season
The 2000-01 Western Professional Hockey League season was the fifth and final season of the Western Professional Hockey League, a North American minor pro
league. 14 teams participated in the regular season, and the Bossier-Shreveport Mudbugs were the league champions.
</item 79>

<item 80>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 80>

<item 81>
Cash Cab (American game show)
Cash Cab Title card for both Canadian and U.S. versions Genre Game show Created by Adam Wood Presented by Ben Bailey (New York version) Beth Melewski (Chicago
version) Country of origin United States Original language (s) English No. of seasons 6 Production Producer (s) Lion Television Running time 24 -- 26 minutes
Release Original network Discovery Channel Original release December 5, 2005 (2005 - 12 - 05) -- April 18, 2012 (2012 - 04 - 18) Chronology Related shows Cash
Cab External links Official website dsc.discovery.com/fansites/cashcab/cashcab.html
</item 81>

<item 82>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 82>

<item 83>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 83>

<item 84>
Exhibition game
However, from 1971 to 1975, NBA teams played preseason exhibitions against American Basketball Association teams. In the early days of the NBA, league clubs
sometimes challenged the legendary barnstorming Harlem Globetrotters, with mixed success. The NBA has played preseason games in Europe and Asia. In the 2006 and
2007 seasons, the NBA and the primary European club competition, the Euroleague, conducted a preseason tournament featuring two NBA teams and the finalists from
that year's Euroleague.[citation needed] In the 1998-99 and 2011-12 seasons, teams were limited to only two preseason games due to lockouts.
</item 84>

<item 85>
2005–06 SPHL season
The 2005–06 Southern Professional Hockey League season was the second season of the Southern Professional Hockey League. The regular season began October 21,
2005, and ended April 12, 2006, after a 56-game regular season and a six-team playoff. The Knoxville Ice Bears won their first SPHL championship.
</item 85>

<item 86>
Packy and Marlon
Packy & Marlon is an educational platform video game developed by WaveQuest and published by Raya Systems for the Super Nintendo Entertainment System. It was
designed to improve self-care behavior in children with Diabetes mellitus type 1. The game achieved some success with treatment groups. It is a part of
educational video game series from Raya that includes "Captain Novolin", "" and "Bronkie the Bronchiasaurus".
</item 86>

<item 87>
NFL (video game)
NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
</item 87>

<item 88>
Lehigh Valley IronPigs
The Lehigh Valley IronPigs are a professional Minor League Baseball team that plays in the International League. The IronPigs are the Triple-A affiliate of the
Philadelphia Phillies. The team plays their home games at Coca-Cola Park in Allentown, Pennsylvania. Coca-Cola Park, which opened for the start of the IronPigs'
first season in 2008, seats up to 8,100, with a capacity of 10,000, and cost $50.25 million to complete. In 2016, "Forbes" listed the IronPigs as the
fourth-most valuable Minor League Baseball team with a value of $43 million.
</item 88>

<item 89>
H.I.V.E. (series)
Higher Institute of Villainous Education (2006) The Overlord Protocol (2007) Escape Velocity (2008) Interception Point / Spook's Tale (2009) (World Book day
Special, only 60 pages long and accompanied with other book) Dreadnought (2009) Rogue (2010) Zero Hour (2012) Aftershock (2014) Deadlock (2015)
</item 89>

<item 90>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 90>

<item 91>
MLB The Show 18
MLB The Show 18 is a baseball video game by SIE San Diego Studio and published by Sony Interactive Entertainment, based on Major League Baseball (MLB). It is
the thirteenth entry of the MLB: The Show franchise, and was released worldwide on March 27, 2018, for PlayStation 4. Aaron Judge is featured as the cover star
for the U.S. version, while Marcus Stroman is on the cover of the Canadian version. A limited amount of people were invited to a closed alpha, which began on
December 22, 2017, until December 26, 2017, to test the online servers. Those who pre-ordered the game received access to the game 4 days early, able to pick up
their copy of the game on March 23, 2018.
</item 91>

<item 92>
Die Hard Trilogy 2: Viva Las Vegas
Die Hard Trilogy 2: Viva Las Vegas is a video game developed by n-Space and published by Fox Interactive for Microsoft Windows and PlayStation in 2000. It is a
sequel to "Die Hard Trilogy", which was based on the "Die Hard" series of action movies. Like its predecessor, the game features three distinct genres; a
third-person shooter, a light gun game, and an action driving game. However, unlike "Die Hard Trilogy", which featured three separate storylines based on the
first three "Die Hard" films, "Die Hard Trilogy 2" features a single original storyline that alternates between the three genres throughout the levels.
</item 92>

<item 93>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 93>

<item 94>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 94>

<item 95>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 95>

<item 96>
Who Wants to Be a Millionaire?
Who Wants to Be a Millionaire? (informally Millionaire) is an international television game show franchise of British origin, created by David Briggs, Mike
Whitehill and Steven Knight. In its format, currently owned and licensed by Sony Pictures Television, large cash prizes are offered for correctly answering a
series of multiple - choice questions of increasing (or, in some cases, random) difficulty. The maximum cash prize (in the original British version) was one
million pounds. Most international versions offer a top prize of one million units of the local currency.
</item 96>

<item 97>
Celeste (video game)
Noel Berry (Skytorn) and Matt Thorson (TowerFall) created a prototype of Celeste in four days during a game jam, now named Celeste Classic. The result was a
difficult platformer with 30 levels for the Pico-8 fantasy video game console designed for speedrunning and precision reflexes. Kill Screen noted that the game
was a departure from Thorson's TowerFall, and had more in common with the game mechanics of his older games and Super Mario Maker work. The developers also took
inspiration from difficult, Super Nintendo-era platformers. Berry and Thorson developed the game into a standalone release with over 200 rooms spread between
eight chapters. They livestreamed parts of their development process on Twitch. The game was also demoed at the 2016 PAX West Indie Megabooth. Celeste released
on Nintendo Switch, PlayStation 4, Xbox One, Windows, Linux and macOS on January 25, 2018. The original Pico-8 prototype is included in the game as an
unlockable minigame. The game will eventually receive a limited collector's edition.
</item 97>

<item 98>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 98>

<item 99>
National Hockey League
The National Hockey League (NHL; French: Ligue nationale de hockey -- LNH) is a professional ice hockey league in North America, currently comprising 31 teams:
24 in the United States and 7 in Canada. The NHL is considered to be the premier professional ice hockey league in the world, and one of the major professional
sports leagues in the United States and Canada. The Stanley Cup, the oldest professional sports trophy in North America, is awarded annually to the league
playoff champion at the end of each season.
</item 99>

<item 100>
Insanely Twisted Shadow Planet
Insanely Twisted Shadow Planet is a shooter puzzle video game developed by Shadow Planet Productions (Fuelcell Games/Gagne International) and published by
Microsoft Studios for Xbox 360 and Microsoft Windows. A self-published DRM-free version with soundtrack included was featured in the Humble Indie Bundle 13.
</item 100>
=== END ITEM id=de842c6eb160f9ec ===
