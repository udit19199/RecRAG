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

=== ITEM id=38e648581f7dd1d2 ===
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
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 1>

<item 2>
Publishers Clearing House
Although PCH advertises its sweepstakes along with magazine subscriptions, no purchase is necessary to enter or win. In 1995, PCH began the tradition of
announcing winners of its $10 million prize just after the Super Bowl. As of 2012, $225 million in prizes have been distributed. Some of its larger prizes are
for $5,000 a week for life, or $10 million. Prizes can also range from $1 Amazon gift cards to $2,500, $1 million or $3 million. The larger cash prizes are paid
in installments, typically with a balloon payment at 30 years, reducing the present value of prizes to much less than their nominal values.
</item 2>

<item 3>
Instant replay in Major League Baseball
MLB was the last of the four major North American professional sports leagues to implement an instant replay review system. Instant replay review was first
implemented during the 2008 season. Under that system, only the umpire crew chief could initiate a review, and one or more members of the umpiring crew would
review the video at the stadium and render the decision to uphold or overturn the call. Only boundary home run calls could be reviewed, either if the initial
call was a home run but might not have been (e.g., spectator interference or a foul ball near the foul pole) or if the initial call was not a home run but might
have been (e.g., the ball hit an object such as a railing beyond the outfield wall and then bounced back onto the field).
</item 3>

<item 4>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 4>

<item 5>
Insanely Twisted Shadow Planet
Insanely Twisted Shadow Planet is a shooter puzzle video game developed by Shadow Planet Productions (Fuelcell Games/Gagne International) and published by
Microsoft Studios for Xbox 360 and Microsoft Windows. A self-published DRM-free version with soundtrack included was featured in the Humble Indie Bundle 13.
</item 5>

<item 6>
Groove Games
Groove Games was a Canadian developer and publisher of video game. Established in 2001, Groove Games had published more than 20 retail game titles on the PC,
Xbox, and PlayStation 2 platforms.
</item 6>

<item 7>
Electronic Super Joy
Electronic Super Joy is a platform video game created by Michael Todd. The game is available for Microsoft Windows, OS X, Linux, Nintendo Wii U, PlayStation 4
and Xbox One. A PlayStation Vita release was planned, but later cancelled. The developers have announced plans to publish it on iOS and Android.
</item 7>

<item 8>
List of Super Bowl halftime shows
The NFL does not pay the halftime show performers an appearance fee, though it covers all expenses for the performers and their entourage of band members
management, technical crew, security personnel, family, and friends. Super Bowl XXVII halftime show with Michael Jackson provided an exception, as the NFL and
Frito - Lay agreed to make a donation and provide commercial time for Jackson's Heal the World Foundation. According to Nielsen SoundScan data, the halftime
performers regularly experience significant spikes in weekly album sales and paid digital downloads due to the exposure. For Super Bowl XLIX, it was reported by
the Wall Street Journal that league officials asked representatives of potential acts if they would be willing to provide financial compensation to the NFL in
exchange for their appearance, in the form of either an up - front fee, or a cut of revenue from concert performances made after the Super Bowl. While these
reports were denied by an NFL spokeswoman, the request had, according to the Journal, received a ``chilly ''response from those involved.
</item 8>

<item 9>
PlayerUnknown's Battlegrounds
Following the Chinese publication deal for the Windows version, Tencent Games and PUBG Corporation additionally announced that they were planning on releasing
two mobile versions based on the game in the country. The first, PUBG: Exhilarating Battlefield, is an abridged version of the original game, and was developed
by Lightspeed & Quantum Studio, an internal division of Tencent Games. The second, PUBG: Army Attack, includes more arcade - style elements, including action
taking place on warships, and was developed by Tencent's Timi Studio. Both versions are free - to - play, and were released for Android and iOS devices on
February 9, 2018. The games had a combined total of 75 million pre-registrations, and ranked first and second on the Chinese iOS download charts at launch.
Following a soft launch in Canada, an English version of Exhilarating Battlefield known as PUBG Mobile, was released worldwide on March 19, 2018.
</item 9>

<item 10>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 10>

<item 11>
Broforce
Broforce is a side-scrolling run-and-gun platform video game developed by Free Lives and published by Devolver Digital. Development began in April 2012 as a
game jam entry and continued with developer and popular support, existing as an Early Access game. The game was released on 15 October 2015 for Microsoft
Windows and OS X, and Linux port followed two days later. A PlayStation 4 version was released on 1 March 2016 and a Nintendo Switch port was released on 6
September 2018.
</item 11>

<item 12>
2005–06 SPHL season
The 2005–06 Southern Professional Hockey League season was the second season of the Southern Professional Hockey League. The regular season began October 21,
2005, and ended April 12, 2006, after a 56-game regular season and a six-team playoff. The Knoxville Ice Bears won their first SPHL championship.
</item 12>

<item 13>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 13>

<item 14>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 14>

<item 15>
MLB The Show 18
MLB The Show 18 is a baseball video game by SIE San Diego Studio and published by Sony Interactive Entertainment, based on Major League Baseball (MLB). It is
the thirteenth entry of the MLB: The Show franchise, and was released worldwide on March 27, 2018, for PlayStation 4. Aaron Judge is featured as the cover star
for the U.S. version, while Marcus Stroman is on the cover of the Canadian version. A limited amount of people were invited to a closed alpha, which began on
December 22, 2017, until December 26, 2017, to test the online servers. Those who pre-ordered the game received access to the game 4 days early, able to pick up
their copy of the game on March 23, 2018.
</item 15>

<item 16>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 16>

<item 17>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 17>

<item 18>
NFL (video game)
NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
</item 18>

<item 19>
Premier League
The Football Association Premier League Ltd (FAPL) is operated as a corporation and is owned by the 20 member clubs. Each club is a shareholder, with one vote
each on issues such as rule changes and contracts. The clubs elect a chairman, chief executive, and board of directors to oversee the daily operations of the
league. The Football Association is not directly involved in the day - to - day operations of the Premier League, but has veto power as a special shareholder
during the election of the chairman and chief executive and when new rules are adopted by the league.
</item 19>

<item 20>
Little League World Series
The Little League Baseball World Series is an annual baseball tournament in the eastern United States for children aged 11 to 13 years old. Originally called
the National Little League Tournament, it was later renamed for the World Series in Major League Baseball. The Series was first held 70 years ago in 1947 and is
held every August in South Williamsport, Pennsylvania. (Although the postal address of the organization is in Williamsport, the Series itself is played at
Howard J. Lamade Stadium and Volunteer Stadium at the Little League headquarters complex in South Williamsport.)
</item 20>

<item 21>
Official game (baseball)
Since most professional baseball games are nine innings long, the fifth inning is used as the threshold for an official game. If the visiting team is leading,
or the game is tied, the end of the fifth inning marks this point. If the home team (which bats last) is already ahead in the score, and theoretically would not
need its half of the fifth inning, then 41⁄2 innings (i.e., the middle of the fifth) is considered an official game. The game is also considered official if the
home team scores to take the lead in the bottom of the fifth inning, since the game would end immediately if the same thing happened in the ninth.
</item 21>

<item 22>
Cinematronics
About 1987, Cinematronics was acquired by Tradewest and renamed the Leland Corporation and continued to make arcade and PC game software. Tradewest was bought
out by WMS in 1994 to become their console division.
</item 22>

<item 23>
Bigfoot (video game)
Bigfoot is a racing video game released in July 1990 for the Nintendo Entertainment System. It was developed by Beam Software and published by Acclaim. The game
was advertised by the legendary monster truck of the same name in the cartoon segment of the 1990 television show, "Video Power", titled "The Power Team". The
show also often used sound effects for the actions of not only Bigfoot, but others as well.
</item 23>

<item 24>
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 24>

<item 25>
Celeste (video game)
The game will eventually receive a limited collector's edition. Thorson stated that he plans to release a set of "farewell levels" for Celeste some time in
2019.
</item 25>

<item 26>
Who Wants to Be a Millionaire?
Who Wants to Be a Millionaire? (informally Millionaire) is an international television game show franchise of British origin, created by David Briggs, Mike
Whitehill and Steven Knight. In its format, currently owned and licensed by Sony Pictures Television, large cash prizes are offered for correctly answering a
series of multiple - choice questions of increasing (or, in some cases, random) difficulty. The maximum cash prize (in the original British version) was one
million pounds. Most international versions offer a top prize of one million units of the local currency.
</item 26>

<item 27>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 27>

<item 28>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 28>

<item 29>
Bottom of the 9th '99
Baltimore Orioles center fielder Brady Anderson is featured on the cover. "Bottom of the 9th '99" does not have a Major League Baseball license, but it is
endorsed by the Major League Baseball Players Association. This game has the 1998 opening day rosters with over 700 players. This game has six playing modes:
exhibition, season, training, trade, statistics, and scenario mode.
</item 29>

<item 30>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 30>

<item 31>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 31>

<item 32>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 32>

<item 33>
PDQ (game show)
PDQ and Baffle are American television game shows created by Heatter-Quigley Productions. Both shows' objective was to guess a given word or phrase in the
shortest amount of time with the fewest letters given as possible.
</item 33>

<item 34>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 34>

<item 35>
Premier League
The Premier League is particularly popular in Asia, where it is the most widely distributed sports programme. In Australia, Fox Sports broadcasts almost all of
the season's 380 matches live, and Foxtel gives subscribers the option of selecting which Saturday 3pm match to watch. In India, the matches are broadcast live
on STAR Sports. In China, the broadcast rights were awarded to Super Sports in a six-year agreement that began in the 2013–14 season. As of the 2013–14 season,
Canadian broadcast rights to the Premier League are jointly owned by Sportsnet and TSN, with both rival networks holding rights to 190 matches per season.
</item 35>

<item 36>
Big Brother 19 (American season)
Following Mark's eviction, the HouseGuests were splattered in the Everyone's A Wiener Head of Household competition. In this competition, HouseGuests must brace
themselves with handholds and footholds inside their hot dog bun. The last HouseGuest standing will be the new Head of Household. Jason was the winner. For
being the first two people to drop in the Head of Household competition, Kevin and Matt became Have - Nots for the week. On Day 66, the Tree of Temptation
turned red. However, nobody accepted the temptation. On Day 66, Jason nominated Matt and Raven, with Matt as the target. On Day 67, Jason, Matt, Raven, Josh,
Paul, and Kevin went on the lookout in the Hide and Go Veto Power of Veto competition. In this competition, HouseGuests had three minutes to individually hide
their locked veto card in the House. Then, one at a time, HouseGuests entered the House and had one minute to attempt to find a veto card.
</item 36>

<item 37>
Drac's Night Out
Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo
Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
</item 37>

<item 38>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 38>

<item 39>
PGA Tour on ABC
PGA Tour on ABC is the "de facto" branding used for telecasts of the main professional golf tournaments of the PGA Tour on the American Broadcasting Company
(ABC) television network in the United States. ABC broadcast the PGA Tour from 1966 to 2006. From 1962 to 2009, ABC served as the broadcast home of The Open
Championship. The British Open on ABC was the longest-running entertainment program in ABC's history and the last-surviving ABC program to debut in the "circle
a" era. ABC also held the broadcast rights of the US Open from 1966 through 1994. and the PGA Championship from 1965 until 1990.
</item 39>

<item 40>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 40>

<item 41>
Packy and Marlon
Packy & Marlon is an educational platform video game developed by WaveQuest and published by Raya Systems for the Super Nintendo Entertainment System. It was
designed to improve self-care behavior in children with Diabetes mellitus type 1. The game achieved some success with treatment groups. It is a part of
educational video game series from Raya that includes "Captain Novolin", "" and "Bronkie the Bronchiasaurus".
</item 41>

<item 42>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 42>

<item 43>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 43>

<item 44>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 44>

<item 45>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 45>

<item 46>
Celeste (video game)
Noel Berry (Skytorn) and Matt Thorson (TowerFall) created a prototype of Celeste in four days during a game jam, now named Celeste Classic. The result was a
difficult platformer with 30 levels for the Pico-8 fantasy video game console designed for speedrunning and precision reflexes. Kill Screen noted that the game
was a departure from Thorson's TowerFall, and had more in common with the game mechanics of his older games and Super Mario Maker work. The developers also took
inspiration from difficult, Super Nintendo-era platformers. Berry and Thorson developed the game into a standalone release with over 200 rooms spread between
eight chapters. They livestreamed parts of their development process on Twitch. The game was also demoed at the 2016 PAX West Indie Megabooth. Celeste released
on Nintendo Switch, PlayStation 4, Xbox One, Windows, Linux and macOS on January 25, 2018. The original Pico-8 prototype is included in the game as an
unlockable minigame. The game will eventually receive a limited collector's edition.
</item 46>

<item 47>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 47>

<item 48>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 48>

<item 49>
NHL on ABC
The NHL on ABC is the branding formerly used for broadcasts of National Hockey League (NHL) games televised on the American Broadcasting Company (ABC) in the
United States. The network first broadcast NHL games during the 1992–93 season under a time-buy agreement with ESPN; ABC resumed regular season game telecasts
on February 6, 2000, as part of a joint contract with ESPN that also gave ABC the rights to select games from each round of the Stanley Cup playoffs.
</item 49>

<item 50>
Exhibition game
However, from 1971 to 1975, NBA teams played preseason exhibitions against American Basketball Association teams. In the early days of the NBA, league clubs
sometimes challenged the legendary barnstorming Harlem Globetrotters, with mixed success. The NBA has played preseason games in Europe and Asia. In the 2006 and
2007 seasons, the NBA and the primary European club competition, the Euroleague, conducted a preseason tournament featuring two NBA teams and the finalists from
that year's Euroleague.[citation needed] In the 1998-99 and 2011-12 seasons, teams were limited to only two preseason games due to lockouts.
</item 50>
=== END ITEM id=38e648581f7dd1d2 ===

=== ITEM id=fb629b32a338ade1 ===
Gold sentences and facts:
Sentence 0: Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
  Fact 0.0: Lancaster Crossing is also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon Crossing.
  Fact 0.1: Lancaster Crossing is an historic ford and ferry on the Pecos River.
  Fact 0.2: Lancaster Crossing is between Crockett County and Pecos County, just southeast of Sheffield, Texas.
  Fact 0.3: Lancaster Crossing is named after nearby Fort Lancaster.
  Fact 0.4: Lancaster Crossing is one of the few natural fords on the Pecos River.
  Fact 0.5: The Pecos River is otherwise known for its steep banks that made crossing difficult.
Sentence 1: Imperial is a census-designated place (CDP) in Pecos County, Texas, United States. The population was 278 at the 2010 census.
  Fact 1.0: Imperial is a census-designated place (CDP) in Pecos County, Texas, United States.
  Fact 1.1: The population of Imperial was 278 at the 2010 census.

Retrieved items:
<item 1>
Fort Irwin National Training Center
Fort Irwin National Training Center is a major training area for the United States military and is a census-designated place located in the Mojave Desert in
northern San Bernardino County, California. Fort Irwin is at an average elevation of . It is located northeast of Barstow, in the Calico Mountains.
</item 1>

<item 2>
Area code 951
Area code 951 is a California telephone area code that was split from area code 909 on July 17, 2004. It covers western Riverside County, including, Beaumont,
Corona, Canyon Lake, Riverside, Temescal Canyon, Woodcrest, Arlington, Mira Loma, Moreno Valley, Perris, Sun City, Lake Elsinore, Wildomar, Murrieta, Temecula,
San Jacinto, Hemet, Lakeview, Nuevo, Norco, Banning, Eastvale, Quail Valley, and Idyllwild.
</item 2>

<item 3>
Howard Mill, California
Howard Mill (also, Howard Mill Station) is a former settlement in Lake County, California. It was located southwest of Three Crossing, at an elevation of 3514
feet (1071 m). Howard Mill still appeared on maps as of 1951.
</item 3>

<item 4>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 4>

<item 5>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 5>

<item 6>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 6>

<item 7>
Imperial, Texas
Imperial is a census-designated place (CDP) in Pecos County, Texas, United States. The population was 278 at the 2010 census.
</item 7>

<item 8>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 8>

<item 9>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 9>

<item 10>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 10>
=== END ITEM id=fb629b32a338ade1 ===

=== ITEM id=1cc2afd39644daab ===
Gold sentences and facts:
Sentence 0: Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments. For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
  Fact 0.0: Because of its neutrality, Yugoslavia would often be rare among Communist countries in having diplomatic relations with right-wing, anti-Communist governments.
  Fact 0.1: Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay.
  Fact 0.2: One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet.
  Fact 0.3: Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown.
  Fact 0.4: Yugoslavia provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
Sentence 1: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 1.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets.
  Fact 1.1: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia.
  Fact 1.2: Tito removed Gošnjak and Hamović due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 2: The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
  Fact 2.0: The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968.
  Fact 2.1: All Warsaw Pact member countries, with the exception of the Socialist Republic of Romania and the People's Republic of Albania, participated in the invasion.
Sentence 3: In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.[citation needed]
  Fact 3.0: In the American Old West, policing was often of very poor quality.
  Fact 3.1: The Army often provided some policing alongside poorly resourced sheriffs and temporarily organized posses.
  Fact 3.2: Public organizations were supplemented by private contractors, notably the Pinkerton National Detective Agency.
  Fact 3.3: The Pinkerton National Detective Agency was hired by individuals, businessmen, local governments and the federal government.
  Fact 3.4: At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.

Retrieved items:
<item 1>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 1>

<item 2>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 2>

<item 3>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 3>

<item 4>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 4>

<item 5>
Warsaw Pact
While the Warsaw Pact was established as a balance of power or counterweight to NATO, there was no direct confrontation between them. Instead, the conflict was
fought on an ideological basis. Both NATO and the Warsaw Pact led to the expansion of military forces and their integration into the respective blocs. The
Warsaw Pact's largest military engagement was Warsaw Pact invasion of Czechoslovakia (with the participation of all Pact nations except Romania and Albania).
The Pact failed to function when the Revolutions of 1989 spread through Eastern Europe, beginning with the Solidarity movement in Poland and its success in June
1989.
</item 5>

<item 6>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 6>

<item 7>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 7>

<item 8>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 8>

<item 9>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 9>

<item 10>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 10>
=== END ITEM id=1cc2afd39644daab ===

=== ITEM id=e18eda97292cb1dd ===
Gold sentences and facts:
Sentence 0: The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and is now a significant tourist attraction in the city.
  Fact 0.0: The Rialto Bridge is also known as Ponte di Rialto in Italian and Ponte de Rialto in Venetian.
  Fact 0.1: The Rialto Bridge is the oldest of the four bridges spanning the Grand Canal in Venice, Italy.
  Fact 0.2: The Rialto Bridge connects the sestieri (districts) of San Marco and San Polo.
  Fact 0.3: The Rialto Bridge has been rebuilt several times since its first construction.
  Fact 0.4: The Rialto Bridge was first constructed as a pontoon bridge in the 12th century.
  Fact 0.5: The Rialto Bridge is now a significant tourist attraction in the city.
Sentence 1: La fida ninfa ("The Faithful Nymph") is an opera by Antonio Vivaldi to a libretto by Scipione Maffei. The opera was first performed for the opening of the Teatro Filarmonico in Verona on 6 January 1732. Among the arias is "Alma oppressa de sorte crudele" ("Soul oppressed by cruel fate").
  Fact 1.0: La fida ninfa ("The Faithful Nymph") is an opera by Antonio Vivaldi.
  Fact 1.1: La fida ninfa has a libretto by Scipione Maffei.
  Fact 1.2: La fida ninfa was first performed for the opening of the Teatro Filarmonico in Verona.
  Fact 1.3: La fida ninfa was first performed on 6 January 1732.
  Fact 1.4: Among the arias of La fida ninfa is "Alma oppressa de sorte crudele" ("Soul oppressed by cruel fate").
Sentence 2: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 2.0: Orlando furioso RV 819 is a three-act opera.
  Fact 2.1: Orlando furioso RV 819 was staged at Teatro San Angelo, Venice in 1714.
  Fact 2.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 2.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 2.4: Orlando furioso RV 819 is a recomposition of an Orlando furioso written by Giovanni Alberto Ristori.
  Fact 2.5: Giovanni Alberto Ristori's Orlando furioso was very successfully staged by Vivaldi and his father's impresa in 1713.
  Fact 2.6: Music from Giovanni Alberto Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 2.7: Vivaldi's first cataloguer, Peter Ryom, did not assign Orlando furioso RV 819 an RV number.
  Fact 2.8: Peter Ryom catalogued Orlando furioso RV 819 as RV Anh. 84.
  Fact 2.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.

Retrieved items:
<item 1>
Ducharme Bridge
The Ducharme Bridge (French: "Pont Ducharme") is a covered bridge with a lattice truss structure, which crosses the Bostonnais River in the center of La
Bostonnais, Quebec. The bridge was built in 1946 and it is long. It was classified as a historic monument in 2006, because it was a late example of an
elaborated town bridge, a truss developed by the Departement of colonization of Quebec at the turn of the 20th century. It was named after Romulus Ducharme, MLA
of Laviolette in 1936-1939 and 1944-1966.
</item 1>

<item 2>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 2>

<item 3>
Rialto Bridge
The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting
the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and
is now a significant tourist attraction in the city.
</item 3>

<item 4>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 4>

<item 5>
Giovanni Battista Lampugnani
Giovanni Battista Lampugnani (c. 1708 – 2 June 1786) was an Italian composer, born in Milan. He studied in Naples where he made his debut as a composer of opera
in 1732. In 1743 he went to London to take over the Opera from Baldassare Galuppi at the King's Theatre, but he soon returned to Milan. Lampugnani later became
the "maestro al cembalo" (meaning "master of the harpsichord") in 1779 at the Teatro alla Scala.
</item 5>

<item 6>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 6>

<item 7>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 7>

<item 8>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 8>

<item 9>
La fida ninfa
La fida ninfa ("The Faithful Nymph") is an opera by Antonio Vivaldi to a libretto by Scipione Maffei. The opera was first performed for the opening of the
Teatro Filarmonico in Verona on 6 January 1732. Among the arias is "Alma oppressa de sorte crudele" ("Soul oppressed by cruel fate").
</item 9>

<item 10>
Freixo Bridge
The Freixo Bridge () which was inaugurated in 1995 is a Portuguese bridge over the Douro river, connecting Vila Nova de Gaia and Porto. The purpose of its
construction was to create an alternative to Arrábida and D. Luis I bridges. The designers of he bridge are António Reis and Daniel de Sousa. The bridge with
total length of 705 m has 8 spans.
</item 10>
=== END ITEM id=e18eda97292cb1dd ===
