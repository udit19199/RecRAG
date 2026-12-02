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

=== ITEM id=5db8b2fb4049e1d1 ===
Gold sentences and facts:
Sentence 0: PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.
  Fact 0.0: PC Magazine is shortened as PCMag.
  Fact 0.1: PC Magazine is an American computer magazine.
  Fact 0.2: PC Magazine is published by Ziff Davis.
Sentence 1:  The magazine focuses on sculpture, its collectors and enthusiasts, but painting and poetry are also frequently featured.
  Fact 1.0: The magazine focuses on sculpture.
  Fact 1.1: The magazine focuses on sculpture collectors.
  Fact 1.2: The magazine focuses on sculpture enthusiasts.
  Fact 1.3: Painting is also frequently featured in the magazine.
  Fact 1.4: Poetry is also frequently featured in the magazine.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
Computer Magazine
Computer Magazine (and their website www.ComputerMagazine.com) is a popular magazine and online news site on computing and technology, offering current news and
reviews of popular and new business and consumer technologies, software, hardware, mobile computing, tablets, PCs, Macs, Windows, Linux, telecom, cellular,
wireless, data, cloud and science news on digital technologies and everything in the "tech-sphere and digi-verse", especially focused on information technology,
devices, software and services and related subjects, such as networking, servers, data centers and corporate data infrastructure technologies, and the Internet.

 Their online site, since 1997, is located at ComputerMagazine.com.

 "Computer Magazine" produces industry instructional and a popular ongoing webcast/podcast talk show and performs evaluations and reviews of IT industry
technology products, hardware, software and services with objective reporting widely respected as independent and objective, and trusted in the industry.
</item 2>

<item 3>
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
</item 3>

<item 4>
Astrobiology Magazine
Astrobiology Magazine (exploring the solar system and beyond), or Astrobiology Mag, is an American NASA-sponsored international online popular science magazine
containing popular science content, which refers to articles for the general reader on science and technology subjects.

 The magazine reports on missions of NASA and other space agencies, as well as presents news of relevant research conducted by various institutions,
universities, and non-profit groups.

 In addition, the magazine provides a forum through which researchers and the general public can oversee the progress made in fields of study that are
associated with the science of astrobiology.

 According to Phys.org, the magazine has a "vast archive of stories covering a broad array of topics ... [and] covers science and nature topics relevant to
space, innovation and biology, with an emphasis on the existence, detection and exploration of life in the universe".

 The magazine was created by Helen Matsos, presently Chief Editor and Executive Producer, and began publication in 2000.
</item 4>

<item 5>
Sculptural Pursuit
Sculptural Pursuit was a quarterly art/literary magazine published by Hammer & Pen Productions, a Denver, Colorado publishing company.

 The magazine focuses on sculpture, its collectors and enthusiasts, but painting and poetry are also frequently featured.
</item 5>

<item 6>
Cult MTL
Cult MTL is an English language arts, culture and news website and monthly print publication, based in Montreal, Quebec, Canada.

 Its first print edition appeared on 7 September 2012.

 It was created only a few months after Montreal's last English-language alternative weekly, "Montreal Mirror", was unceremoniously closed by its parent
company, Quebecor.

 The founding editor's of "Cult MTL" were also involved with the "Mirror".

 In August 2013 the print version of the magazine was started.
</item 6>

<item 7>
Popular Science
Popular Science (also known as PopSci) is an American bi-monthly magazine carrying popular science content, which refers to articles for the general reader on
science and technology subjects.

 "Popular Science" has won over 58 awards, including the American Society of Magazine Editors awards for its journalistic excellence in both 2003 (for General
Excellence) and 2004 (for Best Magazine Section).

 With roots beginning in 1872, "Popular Science" has been translated into over 30 languages and is distributed to at least 45 countries.
</item 7>

<item 8>
ST/Amiga Format
ST Amiga Format was a computer magazine that covered the Atari ST and Amiga computers.

 It was published by Future plc to cover the ever growing market for the, then-new, 16-bit home computers.

 Issues were equally balanced with coverage for both Commodore Amiga and Atari ST systems.

 Issue 1 included a main feature 'ST or Amiga?

 The Choice is Yours', where the pros and cons for each machine was examined.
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
Mary Jo Foley
Mary Jo Foley is an American freelance technology writer, author, podcaster and news editor.

 She regularly writes news, previews, and reviews for Microsoft's strategy, products and technology.

 Foley has been covering news on Microsoft Windows, and previously on Unix-related technology, since 1983, for publications including "ZDNet", "eWeek",
"Baseline", "Redmond magazine" and "PC Magazine".
</item 10>

<item 11>
Exclaim!
Exclaim!

 is a monthly Canadian music magazine that features in-depth coverage of new music across all genres with a special focus on Canadian and cutting-edge artists.

 Content is based on the monthly print publication, which publishes 9 issues per year, distributing over 103,000 copies to over 2,600 locations across Canada.

 The magazine has an average of 361,200 monthly readers.

 Their website, exclaim.ca, has an average of 675,000 unique visitors a month.
</item 11>

<item 12>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 12>

<item 13>
Lance Ulanoff
Lance Ulanoff is an American tech and social media commentator.

 He is a former Editor-in-Chief of "PCMag.com", "PC Magazine", and Mashable and SVP of Content for PCMag Digital Network, and is now an editor at Mashable.

 He spent nearly two decades in the computer technology publishing industry.

 Previously, he edited PCMag.com, the website for "PC Magazine".

 Ulanoff also writes an award-winning and popular column for the website.
</item 13>

<item 14>
Windows: The Official Magazine
Windows: The Official Magazine is a technology magazine produced by Future plc in association with Microsoft, and published worldwide.

 The title describes itself as "A PC magazine for real life", and contains news, features, guides and reviews designed to show readers how to make better use of
their Windows PC.
</item 14>

<item 15>
Computer Magazine
as well as "Computer Magazine" staff writers, and is currently managed and edited by the industry veteran Christopher Swearingin an MCSE and former CIO and
regarded author as well as contributor/reporter for "Computer Magazine" and other publications.
</item 15>

<item 16>
Page 6
Page 6 (subtitled "Atari Users Magazine", and later known as New Atari User) was an independent British publication aimed at users of Atari home computers.

 It was published between 1982 and 1998.

 The computer magazine supported both the Atari 8-bit family of computers (400/800/XL/XE) and the Atari ST range.
</item 16>

<item 17>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 17>

<item 18>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 18>

<item 19>
V3 Gaming PC
V3 Gaming PC is a manufacturer of custom-built personal computers headquartered in Lomita, California.

 The company, founded in 2010 by industry veterans, touts compatibility with 3D gaming technologies such as NVIDIA 3D Vision as a selling point for its
products.

 V3 Gaming PC computers are specifically designed for the gaming and enthusiast markets, and offer different levels of performance for different usage
environments and price segments.

 V3 offers several different models of desktop computers ranging from full-tower systems to small form factor mini-PCs, all of which are liquid-cooled.

 The company also has a range of laptop computers with high-end gaming hardware and full HD displays.

 In the company's review guide, sent to technology publications along with computer samples, they state that they are developing several component-level
products, though none appear to be available at this time.
</item 19>

<item 20>
Computer Press Association
Founded in 1983, the Computer Press Association (CPA) was established to promote excellence in the field of computer journalism.

 The association was composed of working editors, writers, producers, and freelancers who covered issues related to computers and technology.

 The CPA conducted the annual Computer Press Awards, which was the preeminent editorial awards of the computer and technology media.

 The CPA Awards honored outstanding examples in print, broadcast and electronic media.

 Awards were given for print publications, such as PC Magazine; online news media, such as Newsbytes News Network (both were multiple winners); individual
columns and features by well-known journalists such as Steven Levy (author of “”); broadcast awards such as “Best Radio Program”; as well as book awards in
categories such as Best Product Specific Book.

 CPA President Jeff Yablon (1994-1996) developed an updated code of ethics for technology journalists that was adopted by many major trade show groups, most
notably Bruno Blenheim.

 The Computer Press Association disbanded in 2000.
</item 20>
=== END ITEM id=5db8b2fb4049e1d1 ===

=== ITEM id=0e80c1dff300e6cc ===
Gold sentences and facts:
Sentence 0: The Eagles and the Patriots met again in Super Bowl LII , following the 2017 season , with the Eagles taking their revenge 41 -- 33 .
  Fact 0.0: The Eagles and the Patriots met again in Super Bowl LII.
  Fact 0.1: The Eagles and the Patriots met in Super Bowl LII following the 2017 season.
  Fact 0.2: The Eagles beat the Patriots 41 to 33 in Super Bowl LII.
  Fact 0.3: The Eagles took revenge on the Patriots in Super Bowl LII.

Retrieved items:
<item 1>
Super Bowl XXXIX
The 19 yard gain , and a roughing - the - passer penalty on Philadelphia defensive lineman Corey Simon on the same play , set up kicker Adam Vinatieri 's 22 -
yard field goal with 8 : 43 left in the game to increase the score 24 -- 14 in favor of New England . In all three Patriots ' Super Bowl wins in the decade ,
they held a double digit lead in the 4th quarter . The Eagles responded with a long McNabb completion to Owens . However , after reaching the New England 36 -
yard line , McNabb fired a pass over the head of Dorsey Levens , where Tedy Bruschi was waiting to intercept it at the Patriots 24 - yard line . At this point ,
there was only 7 : 20 to play in the game , with the Patriots still up by 10 points . The Eagles did force New England to punt , and got the ball back at their
own 21 - yard line , but with 5 : 40 left in the game . The Eagles then drove 79 yards in 13 plays , however they used a full huddle for the entire drive .
</item 1>

<item 2>
Philadelphia Eagles
As a result , the Eagles and Steelers no longer played each other every year . Currently they are scheduled to meet once every four years in the regular season
, the most recent meeting being in 2016 at Philadelphia , with the Eagles winning 34 - 3 . The Steelers have lost nine straight games on the road against the
Eagles dating back to 1966 , which was also the start of the Super Bowl era . The Eagles lead the all - time series 47 -- 28 -- 3 . Logo and uniforms See also :
Uniform ( American football ) and footnote about Eagles ' uniform numbers . For several decades , the Eagles ' colors were kelly green , silver , and white . In
1954 , the Eagles , along with the Baltimore Colts , became the second team ever in the NFL to put a logo on their helmets , with silver wings on a kelly green
helmet . In 1969 , the team wore two helmet versions : Kelly green with white wings in road games , and white with kelly green wings at home . From 1970 to ' 73
, they wore the white helmets with Kelly green wings exclusively before switching back to Kelly green helmets with silver wings .
</item 2>

<item 3>
Philadelphia Eagles
2002 , 2003 , 2004 , 2006 , 2008 , 2009 , 2010 , 2013 , 2017 Home fields Baker Bowl ( 1933 -- 1935 ) Philadelphia Municipal Stadium ( 1936 -- 1939 , 1941 )
Connie Mack Stadium ( 1940 , 1942 -- 1957 ) Franklin Field ( 1958 -- 1970 ) Veterans Stadium ( 1971 -- 2002 ) Lincoln Financial Field ( 2003 -- present ) The
Philadelphia Eagles are a professional American football franchise based in Philadelphia , Pennsylvania . The Eagles compete in the National Football League (
NFL ) as a member club of the league 's National Football Conference ( NFC ) East division . They are Super Bowl champions , having won Super Bowl LII , their
fourth NFL title , after winning in 1948 , 1949 , and 1960 . The franchise was established in 1933 as a replacement for the bankrupt Frankford Yellow Jackets ,
when a group led by Bert Bell secured the rights to an NFL franchise in Philadelphia .
</item 3>

<item 4>
Philadelphia Eagles
Championship Super Bowl champions quarterbacks Pro Bowl History League history Executive history Championship history Timeline Defunct franchises Franchise
moves and mergers Los Angeles team history Proposed stadiums 1995 -- 2016 American Football League ( 1960 -- 1969 ) Playoffs Merger NFL Championship ( 1920 --
1969 ) Playoff Bowl Records individual team Super Bowl All time win -- loss Last undefeated Tied games Canceled games Controversies Business Owners Properties
Management Council Competition Committee Collective Bargaining Agreement National Football League Players Association Lockouts Media TV NFL Network NFL RedZone
Radio NFL Films Other Officials Stadiums Chronology Awards All - Pro Hall of Fame Foreign players Player conduct Suspensions Player misconduct Combine Draft
Training camp Rivalries NFL Foundation Culture Cheerleading Color Rush Mascots Lore Nicknames Numbers Retired Sports teams based in Pennsylvania Baseball MLB
Philadelphia Phillies Pittsburgh Pirates IL Lehigh Valley IronPigs Scranton / Wilkes - Barre RailRiders EL Altoona Curve Erie SeaWolves Harrisburg Senators
Reading Fightin Phils NYPL State College Spikes Williamsport Crosscutters ALPB Lancaster Barnstormers York Revolution FL Washington Wild Things Basketball NBA
Philadelphia 76ers G League Erie BayHawks Cricket Lehigh Valley Cricket Club Philadelphia Cricket Club Football NFL Philadelphia Eagles Pittsburgh
</item 4>

<item 5>
Super Bowl XXXIX
The Eagles were trying to win their first NFL title since 1960 and the first championship for the city of Philadelphia since Moses Malone 's `` fo ' , fi ' , fo
' '' during the 76ers run to the 1983 NBA Championship . With President George W. Bush being inaugurated for a second time in January , the Eagles were also
trying to end a losing streak -- teams in the city of Philadelphia had lost six straight championships during presidential inauguration years , beginning with
the 76ers loss in 1977 . The streak included the Eagles in Super Bowl XV in 1981 . 1989 was not included in that streak , but 1977 , 1981 , 1985 ( Flyers ) ,
1993 ( Phillies ) , 1997 ( Flyers ) , and 2001 ( 76ers ) were . Television and entertainment ( edit ) The game was televised in the United States by Fox , with
play - by - play announcer Joe Buck and color commentators Cris Collinsworth and Troy Aikman . Pam Oliver ( Patriots sideline ) and Chris Myers ( Eagles
sideline ) served as sideline reporters .
</item 5>

<item 6>
Super Bowl XXXIX
Super Bowl XXXIX - wikipedia Super Bowl XXXIX Jump to : navigation , search Super Bowl XXXIX New England Patriots ( AFC ) Philadelphia Eagles ( NFC ) 24 21
Total NE 0 7 7 10 24 PHI 0 7 7 7 21 Date February 6 , 2005 ( 2005 - 02 - 06 ) Stadium Alltel Stadium , Jacksonville , Florida MVP Deion Branch , Wide Receiver
Favorite Patriots by 7 Referee Terry McAulay Attendance 78,125 Future Hall of Famers Patriots : None Eagles : Brian Dawkins , Terrell Owens Ceremonies National
anthem The combined choirs of the U.S. Military Academy , the U.S. Naval Academy , the U.S. Air Force Academy , and the U.S. Coast Guard Academy , and U.S. Army
Herald Trumpets .
</item 6>

<item 7>
Philadelphia Eagles
Season records Main article : List of Philadelphia Eagles seasons Regular season record ( all - time ) : 568 -- 594 -- 26 Playoff record ( all - time ) : 22 --
21 ( last appearance after beating New England Patriots in Super Bowl LII ) Most points in a season : 474 points ( 2014 ) NFL championships won : 4 ( 3 before
the 1967 NFL - AFL merger created the Super Bowl ) Super Bowls won : 1 out of 3 appearances Passing leader ( all - time ) : Donovan McNabb -- 32,873 yards
Rushing leader ( all - time ) : LeSean McCoy -- 6,792 yards Receiving leader ( all - time ) : Harold Carmichael -- 8,978 yards Winningest coach ( all - time ) :
Andy Reid -- 130 wins Top player by approximate value ( all - time ) : Donovan McNabb -- 126 AV Rivalries New York Giants Main article : Eagles -- Giants
rivalry One of the NFL 's oldest , this rivalry began on October 15 , 1933 when the Giants defeated the newly founded Eagles 56 -- 0 .
</item 7>

<item 8>
Philadelphia Eagles
External links Wikimedia Commons has media related to Philadelphia Eagles . Official website Philadelphia Eagles Founded in 1933 Based and headquartered in
Philadelphia , Pennsylvania Franchise Franchise History Seasons Coaches Quarterbacks Players Stadiums Baker Bowl Philadelphia Municipal Stadium Connie Mack
Stadium Franklin Field Veterans Stadium Lincoln Financial Field Culture Fly , Eagles Fly Swoop Curse of Billy Penn The Lombardi Curse Invincible Philadelphia
Sports Hall of Fame Matt Guokas Sr . Dan Baker Cheerleaders Silver Linings Playbook The Garbage Picking Field Goal Kicking Philadelphia Phenomenon Lore
Frankford Yellow Jackets Pennsylvania Keystoners `` Pennsylvania Polka '' Steagles `` Happy Hundred '' Miracle at the Meadowlands Buddy Ball Fog Bowl Bounty
Bowl series Body Bag Game 4th and 26 Miracle at the New Meadowlands Philly Special Rivalries Dallas Cowboys New York Giants Washington Redskins Pittsburgh
Steelers Division championships ( 13 ) 1947 1948 1949 1980 1988 2001 2002 2003 2006 2013 2017 Conference championships ( 4 ) 1960 1980 2017 League championships
( 4 ) 1948 1949 1960 2017 ( LII ) Retired numbers 5
</item 8>

<item 9>
Super Bowl XXXIX
For the Eagles , with the loss , the city of Philadelphia would not see its first championship since the 76ers swept the 1983 NBA Finals until the next time
their city 's teams played for a championship , when the Phillies won the 2008 World Series . The Eagles did not return to the Super Bowl until 2017 , also with
a 13 - 3 record , and defeating the Falcons and Vikings in the playoffs . The Eagles and the Patriots met again in Super Bowl LII , following the 2017 season ,
with the Eagles taking their revenge 41 -- 33 . This is the last time that a team has won back - to - back Super Bowls , with the Patriots losing their second
playoff game a year later and then , for the next eight years , every team either losing their first playoff game or missing them altogether . The streak was
broken in 2014 when the Seahawks defeated the Panthers and ultimately advanced to the Super Bowl , only to lose to a Patriots goal line stand .
</item 9>

<item 10>
Philadelphia Eagles
Those two championships mark the Eagles as the only NFL team ever to win back - to - back championships by shutouts , defeating the Chicago Cardinals , 7 -- 0 ,
in 1948 -- in a blizzard -- and the Los Angeles Rams , 14 -- 0 , in 1949 . After the 1957 season , the Eagles moved from Connie Mack Stadium to Franklin Field
at the University of Pennsylvania . Franklin Field would seat over 60,000 for the Eagles , whereas Connie Mack had a capacity of 39,000 . The stadium switched
from grass to AstroTurf in 1969 . It was the first NFL stadium to use artificial turf . In 1960 , the Eagles won their third NFL championship , under the
leadership of future Pro Football Hall of Famers Norm Van Brocklin and Chuck Bednarik ; the head coach was Buck Shaw . The 1960 Eagles , by a score of 17 -- 13
, became the only team to defeat Vince Lombardi and his Green Bay Packers in the playoffs .
</item 10>

<item 11>
Super Bowl XXXIX
The Patriots , who entered the Super Bowl after compiling a 14 -- 2 regular season record , became the first team since the 1997 -- 1998 Denver Broncos to win
consecutive Super Bowls . New England also became the second team after the Dallas Cowboys to win three Super Bowls in four years . The Eagles were making their
second Super Bowl appearance after posting a 13 -- 3 regular season record . The game was close throughout , with the teams battling to a 14 -- 14 tie by the
end of the third quarter . The Patriots then scored 10 points in the 4th quarter with Corey Dillon 's 2 - yard touchdown run and Adam Vinatieri 's 22 - yard
field goal . The Eagles then cut their deficit to 24 -- 21 , with quarterback Donovan McNabb 's 30 - yard touchdown pass to receiver Greg Lewis , with 1 : 48
remaining in the game but could not sustain the comeback . Overall , New England forced four turnovers , while Patriots wide receiver Deion Branch was named
Super Bowl MVP for recording 133 receiving yards and tied the Super Bowl record with 11 catches .
</item 11>

<item 12>
Graph query row:
team: Philadelphia Eagles
super_bowl: Super Bowl LII
date_played: 2018
result: None
outcome: None
</item 12>

<item 13>
Super Bowl XXXIX
New England also still had their trio of impact veteran linebackers : Pro Bowler Tedy Bruschi ( 122 tackles , 3.5 sacks , 3 interceptions , and 70 return yards
) , Willie McGinest ( 9.5 sacks , 1 fumble recovery , and 1 interception ) , and Mike Vrabel ( 71 tackles and 5.5 sacks ) , along with Ted Johnson . Vrabel also
frequently played at the tight end position during offensive plays near the opponent 's goal line , recording 2 touchdown receptions . Eagles return to the
Super Bowl ( edit ) Main article : 2004 Philadelphia Eagles season The Eagles gained the 2004 NFC Super Bowl berth after 3 consecutive defeats in the NFC
Championship Game to the St. Louis Rams , Tampa Bay Buccaneers ( who won Super Bowl XXXVII that year ) , and Carolina Panthers , respectively . The Eagles hired
Andy Reid as their head coach in 1999 following two straight losing seasons . That same year , they used their first - round pick in the NFL draft ( the second
overall ) to select quarterback Donovan McNabb .
</item 13>

<item 14>
Philadelphia Eagles
As of the conclusion of the 2016 season , during the Lurie era , the Eagles are 1 -- 4 in conference championship games and 0 -- 1 in Super Bowls . On August 13
, 2009 , the Eagles signed quarterback Michael Vick . On December 6 , 2009 , Andy Reid became only the 5th coach in NFL history to win 100 or more games with a
single team in a single decade . The other four are Tom Landry , Don Shula , Tony Dungy , and Bill Belichick , all Super Bowl winners . McNabb finally had a
complete receiving corps , between first round draft pick Jeremy Maclin , DeSean Jackson 's 1,000 yard season , and Brent Celek ranking among the top 5 tight
ends in the league . Without Brian Dawkins , defensive end Trent Cole stepped up and became the dominant force on defense with 12 sacks , earning him his second
trip to the Pro Bowl and All - Pro honors .
</item 14>

<item 15>
Philadelphia Eagles
This would be Philadelphia 's first Super Bowl win and their fourth league championship ( their first championship since 1960 ) . Foles won Super Bowl MVP going
28 -- 43 with 373 passing yards , 3 touchdowns , and an interception . Nick Foles became the first backup quarterback to start and win a Super Bowl since his
opponent Tom Brady won as the backup for Drew Bledsoe in 2001 .
</item 15>

<item 16>
Super Bowl XXXIX
( 1960 -- 1969 ) Seasons ( 58 ) 1960 1961 1962 1963 1964 1965 1966 1967 1968 1969 1970 1971 1972 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988
1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Championship seasons in
bold Philadelphia Eagles Founded in 1933 Based and headquartered in Philadelphia , Pennsylvania Franchise Franchise History Seasons Coaches Quarterbacks Players
Stadiums Baker Bowl Philadelphia Municipal Stadium Connie Mack Stadium Franklin Field Veterans Stadium Lincoln Financial Field Culture Fly , Eagles Fly Swoop
Curse of Billy Penn The Lombardi Curse Invincible Philadelphia Sports Hall of Fame Matt Guokas Sr . Dan Baker Cheerleaders
</item 16>

<item 17>
Philadelphia Eagles
In 2003 , they won the NFC first seed , but Westbrook went down in Week 17 , culminating in a loss to the Carolina Panthers in their 3rd straight NFC
Championship . 2004 season and Super Bowl XXXIX In 2004 , the Philadelphia Eagles had their best season since 1960 , going 13 -- 1 before resting their starters
and losing their next 2 , clinching the 1st seed for the second year in a row . McNabb set career highs , completing 64 % of his passes for 3,875 yards , though
he did n't play all 16 games . McNabb became the first quarterback ever to throw more than 30 touchdowns and fewer than 10 interceptions in a season . His
success could be attributed to the fact that he had a reliable receiver , Terrell Owens , who got 1,200 yards and 14 touchdowns in 14 games . After beating the
Vikings and Falcons the Eagles advanced to Super Bowl XXXIX , where they dueled the New England Patriots .
</item 17>

<item 18>
Philadelphia Eagles
1944 -- present ) Phil - Pitt `` Steagles '' ( 1943 ) Team nicknames The Birds Championships League championships ( 4 ) NFL championships ( pre-1970 AFL -- NFL
merger ) ( 3 ) 1948 , 1949 , 1960 Super Bowl championships ( 1 ) 2017 ( LII ) Conference championships ( 4 ) NFL Eastern : 1960 NFC : 1980 , 2004 , 2017
Division championships ( 13 ) NFL East : 1947 , 1948 , 1949 NFC East : 1980 , 1988 , 2001 , 2002 , 2003 , 2004 , 2006 , 2010 , 2013 , 2017 Playoff appearances (
25 ) NFL : 1947 , 1948 , 1949 , 1960 , 1978 , 1979 , 1980 , 1981 , 1988 , 1989 , 1990 , 1992 , 1995 , 1996 , 2000 , 2001 , 2002 , 2003 , 2004 , 2006 , 2008 ,
</item 18>

<item 19>
Doug Pederson
Despite becoming major playoff underdogs due to the loss of Wentz , Foles filled in admirably as the starter , allowing Philadelphia to make it to Super Bowl
LII , their first Super Bowl appearance since the 2004 season . Eventual Super Bowl MVP Foles led the team in a 41 - 33 win over the New England Patriots ,
giving them their first Lombardi Trophy in franchise history and their first league championship since 1960 . Head coaching record ( edit ) Team Year Regular
season Postseason Won Lost Ties Win % Finish Won Lost Win % Result PHI 2016 7 9 0 . 438 4th in NFC East -- -- -- -- PHI 2017 13 0 . 813 1st in NFC East 0 1.000
Won Super Bowl LII Total 20 12 0 .
</item 19>

<item 20>
Philadelphia Eagles
Foles had his best game since week 15 and threw for 352 passing yards and 3 touchdowns including an impressive flea flicker touchdown pass . This win marked the
franchise 's third Super Bowl appearance and a berth in Super Bowl LII for a 2005 rematch against Tom Brady and the New England Patriots . With Foles at the
helm , the Eagles started off the game strong , leading the Patriots 22 -- 12 at halftime . In the second half the Patriots gained momentum and for the first
time took the lead in the 4th quarter 33 -- 32 . The Eagles rallied back and scored an 11 - yard Touchdown to tight end Zach Ertz . Later the Eagles converted
on a 46 - yard field goal by Jake Elliott to lead 41 -- 33 . On the final play of the game with 9 seconds left , Brady threw a hail - mary pass directed toward
tight end Rob Gronkowski which was bobbled by Patrick Robinson before being dropped in the end - zone as time expired , securing the win for the Eagles 41 -- 33
, and ending the 58 - year long championship drought .
</item 20>
=== END ITEM id=0e80c1dff300e6cc ===

=== ITEM id=0ae81375f0333402 ===
Gold sentences and facts:
Sentence 0: Robert Harry Philibosian (born 1940) is an American politician.
  Fact 0.0: Robert Harry Philibosian was born in 1940.
  Fact 0.1: Robert Harry Philibosian is an American politician.
Sentence 1: David R. Ignatius (May 26, 1950), is an American journalist and novelist.
  Fact 1.0: David R. Ignatius was born on May 26, 1950.
  Fact 1.1: David R. Ignatius is an American journalist.
  Fact 1.2: David R. Ignatius is an American novelist.

Retrieved items:
<item 1>
Plínio Salgado
Plínio Salgado (] ; January 22, 1895 – December 8, 1975) was a Brazilian politician, writer, journalist, and theologian.

 He founded and led the Brazilian Integralist Action, a far-right political party inspired on the Italian Fascist movement.
</item 1>

<item 2>
Andrew Benjamin
Andrew Benjamin (born 1952, Australia) is an Australian philosopher.

 Currently he holds two academic posts: Distinguished Professor of Philosophy and the Humanities at Kingston University, London and Professor of Philosophy and
Jewish Thought in the Department of Philosophy and the Australian Centre for Jewish Civilization at Monash University, Melbourne, Australia.

 Benjamin first came to critical attention with his writings in continental philosophy, writing articles and editing books on the thinking of Martin Heidegger,
Theodor Adorno, Walter Benjamin, Julia Kristeva and Jean-François Lyotard.

 Benjamin has become involved in the field of architecture, to the extent that he has also taught in various schools of architecture in UK, US and Australia.
</item 2>

<item 3>
Robert Philibosian
Robert Harry Philibosian (born 1940) is an American politician.

 He served as Los Angeles County District Attorney from 1982 to 1984.

 He received his B.A. in history from Stanford University and his law degree from Southwestern Law School, and was admitted to the California State Bar in 1968.

 He is now Of counsel at the law firm of Sheppard, Mullin, Richter & Hampton.
</item 3>

<item 4>
Charles C. W. Cooke
Charles C. W. Cooke (born November 4, 1984) is the editor of "National Review Online".

 He took the role over after Rich Lowry stepped down in June, 2016 (Lowry remains the editor-in-chief of "National Review").

 Cooke is the author of "The Conservatarian Manifesto" and a frequent guest on HBO's "Real Time with Bill Maher".

 In addition to "National Review", he has written for the "New York Times", the "Washington Post", and the "Los Angeles Times".

 Along with Kevin D. Williamson, he hosts the popular "Mad Dogs and Englishmen" podcast.
</item 4>

<item 5>
Body of Lies (novel)
Body of Lies is an American spy thriller novel by David Ignatius, a columnist for "The Washington Post".

 It was published by W. W. Norton in 2007.

 It was originally titled "Penetration" but was renamed after Warner Bros. bought the rights in 2006.

 It was made into a film of the same name in 2008.
</item 5>

<item 6>
Jim Geraghty
Jim Geraghty is a conservative blogger and regular contributor to "National Review Online" and "National Review".

 In addition to writing columns for "National Review", Geraghty also blogs for National Review Online and is a former reporter for States News Service.
</item 6>

<item 7>
Kevin D. Williamson
Kevin Daniel Williamson (born September 18, 1972) is the roving correspondent for "National Review."

 He is also the theater critic for "The New Criterion".

 He was previously deputy managing editor at "National Review".
</item 7>

<item 8>
Mark Krikorian
Mark Krikorian has been the executive director of the Center for Immigration Studies, a think-tank in Washington, D. C., since 1995.

 The Center describes itself as an "independent, non-partisan research organization" in Washington, D. C., that examines and critiques the impact of immigration
on the United States.

 Animated by a "pro-immigrant, low-immigration vision which seeks fewer immigrants, but a warmer welcome for those admitted", the Center was established in 1985
to provide immigration research.

 Krikorian is a regular contributor to the conservative publication "National Review", and is a regular participant at "National Review Online's" "The Corner."
</item 8>

<item 9>
Phil Driscoll
Phil Driscoll (born November 9, 1947) is a trumpeter, singer, composer, and producer.

 He performs in varying music genres and styles which include rock and roll, rhythm and blues, and patriotic music, and is best known for his work in Christian
music and his longterm Christian ministry.

 In 1985, Driscoll won the Grammy Award for Best Gospel Performance – Duo/Group for a duet with Debby Boone on "Keep the Flame Burning", and he has been
nominated for three additional Grammys, two for Best Gospel Performance – Male and one for Best Gospel/Pop Album.

 He has also won three Dove Awards for his music, and the 1999 Christian Country Music Association Award for Best Musician.

 In 2006, Driscoll was found guilty on 2 counts of tax evasion and one count of conspiracy, and was sentenced to serve one year in Federal prison, beginning on
March 14, 2007.
</item 9>

<item 10>
Joe McGinniss
Joseph R. McGinniss, Sr. (December 9, 1942 – March 10, 2014), known as Joe McGinniss, was an American non-fiction writer and novelist.

 The author of twelve books, he first came to prominence with the best-selling "The Selling of the President 1968" which described the marketing of
then-presidential candidate Richard Nixon.

 He is popularly known for his trilogy of bestselling true crime books — "Fatal Vision", "Blind Faith" and "Cruel Doubt" — which were adapted into TV miniseries
in the 1980s and 90s.

 His last book was "The Rogue: Searching for the Real Sarah Palin", an account of Sarah Palin, the former governor of Alaska who was the 2008 Republican
vice-presidential nominee.
</item 10>

<item 11>
David Smick
David M. Smick is a macroeconomic adviser to a select group of prominent global investment funds and a non-fiction author.

 He is the chairman and CEO of Johnson Smick International, a financial advisory firm in Washington, D.C. where he is in partnership with former Federal Reserve
Vice Chairman Manuel H. Johnson.

 Smick wrote an acclaimed book "The World Is Curved" on the financial perils of globalization, in response to "The World Is Flat" bestseller by Thomas Friedman.

 The book received positive reviews by the "USA Today" and "Forbes", was called "astonishingly prescient" by David Brooks and "clairvoyant" by David Ignatius.
</item 11>

<item 12>
Gorgias Press
Gorgias Press is an academic publisher of books and journals covering a range of religious and language studies that include Syriac language, Eastern
Christianity, Ancient Near East, Arabic and Islam, Early Christianity, Judaism, and more.

 Gorgias Press was founded in 2001 by George Kiraz, and is based in Piscataway, New Jersey.

 Authors include Sebastian Brock, Clinton Bennett, David C. Parker, Andrei Orlov, Iain Torrance, Philip Khuri Hitti, George Percy Badger, Ignatius Zakka I Iwas,
Ignatius Afram I Barsoum, Ignatius Elias III, Carl Brockelmann, Aziz Suryal Atiya, and William Hatch.
</item 12>

<item 13>
Robert Suettinger
Robert Suettinger was United States President Bill Clinton's national intelligence officer for East Asia at the National Intelligence Council (NIC) from
1997-1998.

 While there, Suettinger oversaw the preparation of national intelligence estimates for the director of the Central Intelligence Agency.

 His areas of specialty included the People's Republic of China and the North Korean nuclear weapons program.

 After working in the Clinton administration, Suettinger has been a senior analyst for the Brookings Institution where he wrote the book "Beyond Tiananmen – The
Politics of U.S.-China Relations, 1989-2000".

 He also is a senior advisor at The Stimson Center.
</item 13>

<item 14>
David Finnegan
David Ignatius Finnegan (January 28, 1941 – October 12, 2015) was an American attorney, talk show host, and politician.

 He was a partner at Finnegan, Underwood, Ryan & Tierney.
</item 14>

<item 15>
David Ignatius
David R. Ignatius (May 26, 1950), is an American journalist and novelist.

 He is an associate editor and columnist for "The Washington Post".

 He also co-hosts PostGlobal, an online discussion of international issues at Washingtonpost.com, with Fareed Zakaria.

 He has written nine novels, including "Body of Lies", which director Ridley Scott adapted into a film.

 He is a former Adjunct Lecturer at the Kennedy School of Government at Harvard University and currently Senior Fellow to the Future of Diplomacy Program.

 He has received numerous honors, including the Legion of Honor from the French Republic, the Urbino World Press Award from the Italian Republic, and a lifetime
achievement award from the International Committee for Foreign Journalism.
</item 15>

<item 16>
Lewis Nicola
Lewis Nicola (1717 – August 9, 1807) was an Irish-born American military officer, merchant, and writer who held various military and civilian positions
throughout his career.

 Nicola is most notable for authoring the Newburgh letter, which urged George Washington to assume a royal title.

 Born in Dublin, Ireland, Nicola had been an officer in the British Army, serving in Europe before immigrating to the Thirteen Colonies.

 Establishing a residence in Philadelphia with his family, Nicola opened a library in 1767 and was active in colonial philosophical organizations.

 As a result of his work to establish the American Philosophical Society, he was elected as one of its curators.

 When the American Revolution broke out, Nicola offered his services to the colonial government, which eventually appointed him to various positions with local
forces.
</item 16>

<item 17>
Richard Ziser
Richard Ziser is a Nevada Real Estate Investor, Socially Conservative Political activist and U.S. Republican Politician.

 He was born June 7, 1953, in Pomona, CA., and has resided in Las Vegas Nevada since 1991.

 He graduated from California State Polytechnic University, Pomona (Cal Poly Pomona) with a BS in Industrial Engineering, 1976; then subsequently from Simon
Greenleaf University in Santa Ana, Ca.

 (now a campus of Trinity International University, with an MA in Christian Apologetics in 1989.
</item 17>

<item 18>
Philip K. Dick
Philip Kindred Dick (December 16, 1928 – March 2, 1982) was an American writer notable for publishing works of science fiction.
</item 18>

<item 19>
Richard W. Aldrich
Richard Warren Aldrich is an American neuroscientist who is currently the Karl Folkers Chair of Interdisciplinary Medical Research and Professor of Neurobiology
in the School of Biological Sciences at the University of Texas.

 Graduating from the University of Arizona with a BS in Biological Sciences (1975), Aldrich went on to earn a Ph. D. in Neuroscience from Stanford University
(1980).

 After completing a post-doctoral fellowship in physiology at Yale University under the direction of W. Knox Chandler and Charles F. Stevens, Aldrich was hired
to teach at Yale, instructing in the Department of Molecular Neurobiology.

 In 1985, Aldrich returned to Stanford to teach neurobiology and physiology, eventually serving as Chair of the Department of Molecular and Cellular Physiology
from 2001 to 2004.

 He was an Investigator in the Howard Hughes Medical Institute from 1990 until 2006.

 Aldrich's research has focused on the "molecular mechanisms of ion channel function and their role in electrical signaling."

 Aldrich has served as the President of the Society of General Physiologists and the Biophysical Society.
</item 19>

<item 20>
David I. Walsh
David Ignatius Walsh (November 11, 1872June 11, 1947) was a United States politician from Massachusetts.

 A member of the Democratic Party, he served as the 46th Governor of Massachusetts before serving several terms in the United States Senate.
</item 20>
=== END ITEM id=0ae81375f0333402 ===

=== ITEM id=ca300c28931d886e ===
Gold sentences and facts:
Sentence 0: Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes .
  Fact 0.0: Mount Baker-Snoqualmie National Forest is in the North Cascades range of Washington
  Fact 0.1: Nooksack Falls is in the North Cascades range of Washington
  Fact 0.2: Deer hunting scenes are associated with Mount Baker-Snoqualmie National Forest
  Fact 0.3: Deer hunting scenes are associated with Nooksack Falls
Sentence 1: St. Theodosius Russian Orthodox Cathedral , in the Tremont neighborhood of Cleveland , Ohio . The name plaque is clearly visible in one scene . Lemko Hall , Cleveland , Ohio . Also located in Tremont , the wedding banquet was filmed here . The name is clearly visible in one scene . U.S. Steel Central Furnaces in Cleveland , Ohio . Opening sequence steel mill scenes . Patpong , Bangkok , Thailand , the area used to represent Saigon 's red light district . Sai Yok , Kanchanaburi Province , Thailand Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes . Steubenville , Ohio , for some mill and neighborhood shots . Struthers , Ohio , for external house and long - range road shots . Also including , the town 's bowling alley is the Bowladrome Lanes , located at 56 State Street , Struthers , Ohio . Weirton , West Virginia , for mill and trailer shots . River Kwai , Thailand , Prison camp and initial Russian roulette scene .
  Fact 1.0: St. Theodosius Russian Orthodox Cathedral is in the Tremont neighborhood of Cleveland, Ohio
  Fact 1.1: The name plaque of St. Theodosius Russian Orthodox Cathedral is clearly visible in one scene
  Fact 1.2: Lemko Hall is in Cleveland, Ohio
  Fact 1.3: Lemko Hall is also located in Tremont
  Fact 1.4: The wedding banquet was filmed at Lemko Hall
  Fact 1.5: The name of Lemko Hall is clearly visible in one scene
  Fact 1.6: U.S. Steel Central Furnaces are in Cleveland, Ohio
  Fact 1.7: Opening sequence steel mill scenes are at U.S. Steel Central Furnaces
  Fact 1.8: Patpong, Bangkok, Thailand is the area used to represent Saigon's red light district
  Fact 1.9: Sai Yok is a location in Kanchanaburi Province, Thailand
  Fact 1.10: Mount Baker-Snoqualmie National Forest is in the North Cascades range of Washington
  Fact 1.11: Nooksack Falls is in the North Cascades range of Washington
  Fact 1.12: Deer hunting scenes are associated with Mount Baker-Snoqualmie National Forest
  Fact 1.13: Deer hunting scenes are associated with Nooksack Falls
  Fact 1.14: Steubenville, Ohio is a location used for some mill and neighborhood shots
  Fact 1.15: Struthers, Ohio is a location used for external house and long-range road shots
  Fact 1.16: The town's bowling alley is the Bowladrome Lanes
  Fact 1.17: The Bowladrome Lanes are located at 56 State Street, Struthers, Ohio
  Fact 1.18: Weirton, West Virginia is a location used for mill and trailer shots
  Fact 1.19: River Kwai, Thailand is the location of the prison camp and initial Russian roulette scene

Retrieved items:
<item 1>
The Deer Hunter
During the helicopter stunt , the runners caught on the rope bridge as the helicopter rose , it threatened to seriously injure De Niro and Savage . The actors
gestured and yelled furiously to the crew in the helicopter to warn them . Footage of this is included in the film . According to Cimino , De Niro requested a
live cartridge in the revolver for the scene in which he subjects John Cazale 's character to an impromptu game of Russian roulette , to heighten the intensity
of the situation . Cazale agreed without protest , but obsessively rechecked the gun before each take to make sure that the live round was n't next in the
chamber . While appearing later in the film , the first scenes shot upon arrival in Thailand were the hospital sequences between Walken and the military doctor
. Deeley believed that this scene was `` the spur that would earn him an Academy Award . '' In the final scene in the gambling den between Mike and Nick ,
Cimino had Walken and De Niro improvise in one take .
</item 1>

<item 2>
The Deer Hunter
The Deer Hunter - wikipedia The Deer Hunter Jump to : navigation , search For other uses , see Deer Hunter ( disambiguation ) . The Deer Hunter UK theatrical
release poster Directed by Michael Cimino Produced by Barry Spikings Michael Deeley Michael Cimino John Peverall Screenplay by Deric Washburn Story by Deric
Washburn Michael Cimino Louis Garfinkle Quinn K. Redeker Starring Robert De Niro John Cazale John Savage Meryl Streep Christopher Walken Music by Stanley Myers
Cinematography Vilmos Zsigmond Edited by Peter Zinner Production company EMI Distributed by Universal Pictures Release date December 8 , 1978 ( 1978 - 12 - 08 )
( Los Angeles ) February 23 , 1979 ( 1979 - 02 - 23 ) ( United States ) Running time 183 minutes Country United States Language English Russian Vietnamese
French Budget $15 million Box office $49 million The Deer Hunter is a 1978 American epic war drama film co-written and directed by Michael Cimino about a trio
of Russian American steelworkers whose lives are changed forever after they fight in the Vietnam War .
</item 2>

<item 3>
The Deer Hunter
First half of video on YouTube . ^ Jump up to : Deeley , p. 177 ^ Jump up to : Deeley , p. 178 ^ Jump up to : Deeley , p. 173 Jump up ^ `` City Lands Good Share
of Movies '' . The Vindicator . Youngstown . Associated Press . December 10 , 1995 . p . B5 . Jump up ^ Deeley , p. 175 Jump up ^ Playing The Deer Hunter : An
interview with John Savage . Blue Underground . Interview with the actor Savage , located on the UK Region 2 DVD and StudioCanal Blu - Ray . First half of video
on YouTube Jump up ^ Deeley , p. 176 ^ Jump up to : Ebert , Roger & Siskel , Gene ( hosts ) ; Flaum , Thea & Solley , Ray ( producers ) ; Denny , Patterson (
director ) . ( 1979 ) . Sneak Previews : Oscar Preview for 1978 . ( Television Production ) . Chicago , IL : WTTW .
</item 3>

<item 4>
The Deer Hunter
Cazale never saw the finished film . Meryl Streep as Linda . Prior to The Deer Hunter , Streep was seen briefly in Fred Zinnemann 's Julia ( 1977 ) and the
eight - hour miniseries Holocaust ( 1978 ) . In the screenplay , Streep 's role was negligible . Cimino explained the set - up to Streep and suggested that she
write her own lines . George Dzundza as John Welsh Pierre Segui as Julien Grinda Shirley Stoler as Steven 's mother Chuck Aspegren as Peter `` Axel '' Axelrod .
Aspegren was not an actor ; he was the foreman at an East Chicago steelworks visited early in pre-production by De Niro and Cimino . They were so impressed with
him that they offered him the role . He was the second person to be cast in the film , after De Niro . Rutanya Alda as Angela Ludhjduravic - Pushkov Amy Wright
as Bridesmaid Joe Grifasi as Bandleader While producer Deeley was pleased with the revised script , he was still concerned about being able to sell the film .
</item 4>

<item 5>
The Deer Hunter
( Television Production ) . Chicago , IL : WTTW . ^ Jump up to : The Deer Hunter ( 1978 ) -- Filming locations Jump up ^ `` Lemko Hall '' . The Encyclopedia of
Cleveland History . May 24 , 2002 . Jump up ^ `` 7 Movie Locations in Bangkok - Bangkok.com Magazine '' . Bangkok.com . Retrieved 2016 - 10 - 17 . Jump up ^ Nam
, Suzanne ( 2012 ) . Moon Thailand . Avalon Travel . p. 320 . ISBN 9781598809695 . Jump up ^ Krause , Mariella ( 2013 ) . Lonely Planet Pacific Northwest 's
Best Trips . Lonely Planet . p. 118 . ISBN 1741798159 . Jump up ^ `` The Deer Hunter film locations ( 1978 ) '' . Movie-locations.com . Retrieved 2016 - 10 - 17
. Jump up ^ Randy Fox Writer and photographer ( 2012 - 05 - 05 ) .
</item 5>

<item 6>
The Deer Hunter
Vietnam and the Russian roulette scenes ( edit ) The Viet Cong Russian roulette scenes were shot in real circumstances , with real rats and mosquitoes , as the
three principals ( De Niro , Walken , and Savage ) were tied up in bamboo cages erected along the River Kwai . The woman who was given the task of casting the
extras in Thailand had much difficulty finding a local to play the vicious - looking individual who runs the game . The first actor hired turned out to be
incapable of slapping De Niro in the face . The caster then found a local Thai man with a particular dislike of Americans , and cast him accordingly . De Niro
suggested that Walken be slapped for real by one of the guards without any warning . The reaction on Walken 's face was genuine . Producer Deeley has said that
Cimino shot the brutal Vietcong Russian roulette scenes brilliantly and more efficiently than any other part of the film . De Niro and Savage performed their
own stunts in the fall into the river , filming the 30 foot drop 15 times in two days .
</item 6>

<item 7>
The Deer Hunter
The three soldiers are played by Robert De Niro , Christopher Walken , and John Savage , with John Cazale ( in his final role ) , Meryl Streep , and George
Dzundza playing supporting roles . The story takes place in Clairton , Pennsylvania , a small working class town on the Monongahela River south of Pittsburgh ,
and in Vietnam . The film was based in part on an unproduced screenplay called The Man Who Came to Play by Louis Garfinkle and Quinn K. Redeker , about Las
Vegas and Russian roulette . Producer Michael Deeley , who bought the script , hired writer / director Michael Cimino who , with Deric Washburn , rewrote the
script , taking the Russian roulette element and placing it in the Vietnam War . The film went over-budget and over-schedule , and ended up costing $15 million
. The scenes depicting Russian roulette were highly controversial after the film 's release .
</item 7>

<item 8>
The Deer Hunter
Struthers , Ohio , for external house and long - range road shots . Also including , the town 's bowling alley is the Bowladrome Lanes , located at 56 State
Street , Struthers , Ohio . Weirton , West Virginia , for mill and trailer shots . River Kwai , Thailand , Prison camp and initial Russian roulette scene .
Post-production ( edit ) By this point , The Deer Hunter had cost $13 million and the film still had to go through an arduous post-production . Film editor
Peter Zinner was given 600,000 feet of printed film to edit , a monumental task at the time . Producers Spikings and Deeley were pleased with the first cut ,
which ran for three and a half hours . `` We were thrilled by what we saw , '' wrote Deeley , `` and knew that within the three and a half hours we watched
there was a riveting film . '' Executives from Universal , including Lew Wasserman and Sid Sheinberg , were not very enthusiastic . `` I think they were shocked
, '' recalled Spikings . `` What really upset them was ' God Bless America ' .
</item 8>

<item 9>
The Deer Hunter
Sound design ( edit ) The Deer Hunter was Cimino 's first film to use Dolby noise - reduction system . `` What Dolby does , '' replied Cimino , `` is to give
you the ability to create a density of detail of sound -- a richness so you can demolish the wall separating the viewer from the film . You can come close to
demolishing the screen . '' It took five months to mix the soundtrack . One short battle sequence -- 200 feet of film in the final cut -- took five days to dub
. Another sequence recreated the 1975 American evacuation of Saigon ; Cimino brought the film 's composer , Stanley Myers , out to the location to listen to the
auto , tank , and jeep horns as the sequence was being photographed . The result , according to Cimino : Myers composed the music for that scene in the same key
as the horn sounds , so the music and the sound effects would blend with the images to create one jarring , desolate experience .
</item 9>

<item 10>
The Deer Hunter
His direction to his actors : `` You put the gun to your head , Chris , you shoot , you fall over and Bobby cradles your head . '' Filming locations ( edit )
Lemko Hall St. Theodosius Russian Orthodox Cathedral , in the Tremont neighborhood of Cleveland , Ohio . The name plaque is clearly visible in one scene . Lemko
Hall , Cleveland , Ohio . Also located in Tremont , the wedding banquet was filmed here . The name is clearly visible in one scene . U.S. Steel Central Furnaces
in Cleveland , Ohio . Opening sequence steel mill scenes . Patpong , Bangkok , Thailand , the area used to represent Saigon 's red light district . Sai Yok ,
Kanchanaburi Province , Thailand Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes .
Steubenville , Ohio , for some mill and neighborhood shots . Struthers , Ohio , for external house and long - range road shots .
</item 10>

<item 11>
The Deer Hunter
The cast and crew viewed large amounts of news footage from the war to ensure authenticity . The film was shot over a period of six months . The Clairton scenes
comprise footage shot in eight different towns in four states : West Virginia , Pennsylvania , Washington , and Ohio . The initial budget of the film was $8.5
million . Meryl Streep accepted the role of the `` vague , stock girlfriend '' , in order to remain for the duration of filming with John Cazale , who had been
diagnosed with lung cancer . De Niro had spotted Streep in her stage production of The Cherry Orchard and had suggested that she play his girlfriend Linda .
Before the beginning of principal photography , Deeley had a meeting with the film 's appointed line producer Robert Relyea . Deeley hired Relyea after meeting
him on the set of Bullitt ( 1968 ) and was impressed with his experience . However , Relyea declined the job , refusing to disclose his reason why . Deeley
suspected that Relyea sensed in director Cimino something that would have made production difficult .
</item 11>

<item 12>
The Deer Hunter
2 Washburn 's claim 3.2. 3 Deeley 's reaction to the revised script 4 Filming 4.1 The wedding scenes 4.2 The bar and the steel mill 4.3 Hunting the deer 4.4
Vietnam and the Russian roulette scenes 4.5 Filming locations 5 Post-production 5.1 Sound design 5.2 Previews 6 Soundtrack 6.1 Selected tracks 7 Release 8
Analysis 8.1 Controversy over Russian roulette 8.1. 1 Critics ' response 8.1.
</item 12>

<item 13>
The Deer Hunter
In the end , it took 51 minutes . Deeley believes that Cimino always planned to make this prologue last for an hour , and `` the plan was to be advanced by
stealth rather than straight dealing . '' At this point in the production , nearly halfway through principal photography , Cimino was already over budget , and
producer Spikings could tell from the script that shooting the extended scene could sink the project . The bar and the steel mill ( edit ) The bar was specially
constructed in an empty storefront in Mingo Junction , Ohio for $25,000 ; it later became an actual saloon for local steel mill workers . U.S. Steel allowed
filming inside its Cleveland mill , including placing the actors around the furnace floor , only after securing a $5 million insurance policy . Other filming
took place in Pittsburgh . Hunting the Deer ( edit ) The first deer to be shot was depicted in a `` gruesome close - up '' , although he was hit with a
tranquilizer dart . The stag that Michael allows to get away later was the same one used on TV commercials for the Connecticut Life Insurance Company .
</item 13>

<item 14>
The Deer Hunter
`` ' The Deer Hunter ' And ' Reckless ' : Hollywood Briefly Comes To The Factory Valleys ( PHOTOS ) '' . Huffington Post . Retrieved 2016 - 10 - 17 . Jump up ^
`` History - Struthers , Ohio '' . Strutherscommunity.weebly.com . Retrieved 2016 - 10 - 17 . Jump up ^ `` Youngstown News , Bowladrome Lanes owners reflect on
40 years in the business '' . Vindy.com . Retrieved 2016 - 10 - 17 . Jump up ^ Sterling , Joe ( July 5 , 1077 ) . `` '' Deer Hunter '' Filming Under Way `` .
Weirton Daily Times . West Virginia Division of Culture and History . Jump up ^ `` The Deer Hunter film locations '' . The Worldwide Guide To Movie Locations .
September 7 , 2015 . ^ Jump up to : McLellan , Dennis ( November 16 , 2007 ) . `` Peter Zinner , 88 ; film editor won Oscar for ' The Deer Hunter ' '' . Los
Angeles Times .
</item 14>

<item 15>
The Deer Hunter
As a result , Cimino was acting without the day - to - day supervision of a producer . Because Deeley was busy overseeing in the production of Sam Peckinpah 's
Convoy ( 1978 ) , he hired John Peverall to oversee Cimino 's shoot . Peverall 's expertise with budgeting and scheduling made him a natural successor to Relyea
, and Peverall knew enough about the picture to be elevated to producer status . `` John is a straightforward Cornishman who had worked his way up to become a
production supervisor , '' wrote Deeley , `` and we employed him as EMI 's watchman on certain pictures . '' The wedding scenes ( edit ) St. Theodosius Russian
Orthodox Cathedral in Cleveland , Ohio . Site of the wedding scene . The wedding scenes were filmed at the historic St. Theodosius Russian Orthodox Cathedral in
the Tremont neighborhood of Cleveland , Ohio . The wedding took five days to film . St. Theodosius ' Father Stephen Kopestonsky was cast as the priest at the
wedding . The reception scene was filmed at nearby Lemko Hall .
</item 15>

<item 16>
The Deer Hunter
The reception scene was filmed at nearby Lemko Hall . The amateur extras lined up for the crowded wedding - dance sequences drank real liquor and beer . The
scenes were filmed in the summer , but were set in the fall . To accomplish a look of fall , individual leaves were removed from deciduous trees . Zsigmond also
had to desaturate the colors of the exterior shots , partly in camera and in the laboratory processing . The production manager asked each of the Russian
immigrant extras to bring to the location a gift - wrapped box to double for wedding presents . The manager figured if the extras did this , not only would the
production save time and money , but the gifts would also look more authentic . Once the unit wrapped and the extras disappeared , the crew discovered to their
amusement that the boxes were n't empty but filled with real presents , from china to silverware . `` Who got to keep all these wonderful offerings , '' wrote
Deeley `` is a mystery I never quite fathomed . '' Cimino originally claimed that the wedding scene would take up 21 minutes of screen time . In the end , it
took 51 minutes .
</item 16>

<item 17>
The Deer Hunter
Additionally , director Cimino instructed the props department to fashion complete Pennsylvania IDs for each of them , including driver 's licenses , medical
cards , and various other pieces of paraphernalia , in order to enhance each actor 's sense of his character . Pre-production ( edit ) There has been
considerable debate , controversy , and conflicting stories about how The Deer Hunter was initially developed and written . Director and co-writer Michael
Cimino , writer Deric Washburn , and producers Barry Spikings and Michael Deeley all have different versions of how the film came to be . Development ( edit )
In 1968 , the record company EMI formed a new company called EMI Films , headed by producers Barry Spikings and Michael Deeley . Deeley purchased the first
draft of a spec script called The Man Who Came to Play , written by Louis Garfinkle and Quinn K. Redeker , for $19,000 . The spec script was about people who go
to Las Vegas to play Russian roulette . `` The screenplay had struck me as brilliant , '' wrote Deeley , `` but it was n't complete .
</item 17>

<item 18>
The Deer Hunter
The Deer Hunter unleashed a new , raw dynamic in combat and action , paving the way for Platoon , Saving Private Ryan and Clint Eastwood 's Iwo Jima films . ''
In a 2011 interview with Rotten Tomatoes , actor William Fichtner retrospectively stated that he and his partner were silenced after seeing the film , stating
that `` the human experience was just so pointed ; their journeys were so difficult , as life is sometimes . I remember after seeing it , walking down the
street -- I actually went with a girl on a date and saw The Deer Hunter , and we left the theater and walked for like an hour and nobody said anything ; we were
just kind of stunned about that . '' The deaths of approximately twenty - five people who died playing Russian roulette were reported as having been influenced
by scenes in the movie . Honors and recognition ( edit ) In 1996 , The Deer Hunter was selected for preservation in the United States National Film Registry by
the Library of Congress as being `` culturally , historically , or aesthetically significant '' .
</item 18>

<item 19>
The Deer Hunter
73 ^ Jump up to : Parker , p. 129 Jump up ^ `` Richard Shepard Talks John Cazale Doc , Plus The Trailer For ' I Knew It Was You ' '' . The Playlist . June 1 ,
2010 . Retrieved 2010 - 09 - 24 . ^ Jump up to : Deeley , p. 170 ^ Jump up to : Parker , p. 128 Jump up ^ Deeley , p. 167 ^ Jump up to : Deeley , p. 171 ^ Jump
up to : DVD commentary by director Michael Cimino and film critic F.X. Feeney . Included on The Deer Hunter UK region 2 DVD release and the StudioCanal Blu -
Ray . ^ Jump up to : Deeley , p. 2 ^ Jump up to : Deeley , p. 163 ^ Jump up to : Deeley , p. 164 Jump up ^ Deeley , p. 166 Jump up ^ Wasburn , Deric The Deer
Hunter script ( Unspecified draft ) . DailyScript.com . Retrieved 2011 - 05 - 30 .
</item 19>

<item 20>
The Deer Hunter
I 'd been working 20 hours a day for a month . I got on the plane the next day , and I went back to Manhattan and my carpenter job . '' Deeley 's reaction to
the revised script ( edit ) Deeley felt the revised script , now called The Deer Hunter , broke fresh ground for the project . The protagonist in the Redeker /
Garfinkle script , Merle , was an individual who sustained a bad injury in active service and was damaged psychologically by his violent experiences , but was
nevertheless a tough character with strong nerves and guts . Cimino and Washburn 's revised script distilled the three aspects of Merle 's personality and
separated them out into three distinct characters . They became three old friends who grew up in the same small industrial town and worked in the same steel
mill , and in due course were drafted together to Vietnam . In the original script , the roles of Merle ( later renamed Mike ) and Nick were reversed in the
last half of the film . Nick returns home to Linda , while Mike remains in Vietnam , sends money home to help Steven , and meets his tragic fate at the Russian
roulette table .
</item 20>
=== END ITEM id=ca300c28931d886e ===
