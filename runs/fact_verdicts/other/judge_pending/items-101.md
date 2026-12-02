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

=== ITEM id=0c5b1c83053b23b8 ===
Gold sentences and facts:
Sentence 0: Reading Full name Reading Football Club Nickname ( s ) The Royals Founded 1871 ; 147 years ago ( 1871 ) Ground Madejski Stadium Ground Capacity 24,161 Owner Dai Yongge and Dai Xiuli ( majority ) Chairman Sir John Madejski Manager Jaap Stam League Championship 2016 -- 17 Championship , 3rd Website Club website Home colours Away colours Current season
  Fact 0.0: The full name of the club is Reading Football Club.
  Fact 0.1: The club's nickname is The Royals.
  Fact 0.2: Reading was founded in 1871.
  Fact 0.3: Reading was founded 147 years ago.
  Fact 0.4: Reading's ground is Madejski Stadium, with a ground capacity of 24,161.
  Fact 0.5: Reading's owners are Dai Yongge and Dai Xiuli (majority).
  Fact 0.6: Reading's chairman is Sir John Madejski.
  Fact 0.7: Reading's manager is Jaap Stam.
  Fact 0.8: Reading competed in the Championship in the 2016-17 season, finishing 3rd.
  Fact 0.9: Reading's website is listed as the club website.
Sentence 1: Reading Football Club ownership structure : 75 % Owned by Renhe Sports Management Ltd , 100 % owned by Xiu Li Dai and Yongge Dai . 25 % Owned by Narin Niruttinanon
  Fact 1.0: Reading Football Club's ownership structure is 75% owned by Renhe Sports Management Ltd.
  Fact 1.1: Renhe Sports Management Ltd is 100% owned by Xiu Li Dai and Yongge Dai.
  Fact 1.2: 25% of Reading Football Club is owned by Narin Niruttinanon.

Retrieved items:
<item 1>
Reading F.C.
On 24 May 2007 , it was announced that planning permission had been granted to extend the stadium to a capacity of 36,900 . Reading have made plans for a new
training ground at Bearwood Golf Club to replace Hogwood park their current training facility . On 5 July 2016 , at the end of Eamonn Dolan 's funeral , Reading
announced that the North Stand would be renamed the `` Eamonn Dolan Stand '' . Support ( edit ) See also : Supporters ' Trust at Reading Supporters at a Reading
match at Elm Park in 1913 In 2001 , Reading became the first football club to register their fans as an official member of their squad , giving the `` player ''
registered with squad number 13 as ' Reading Fans ' . Rivalries ( edit ) Before going out of business in 1992 , Aldershot were Reading 's biggest rivals . There
was a strong rift between the two sets of fans , with fighting between fans occurring on several occasions . Strong feelings remain between fans of Reading and
fans of Aldershot Town , the refounded club in Aldershot .
</item 1>

<item 2>
Graph query row:
club: Reading Football Club
owner: Dai Xiuli
relationship: RELATED_TO
role: majority owner
relation: None
relationship_detail: None
fact: None
context: None
</item 2>

<item 3>
Reading F.C.
This deal continued until the team entered administration in October 2014 . The sponsorship deal ended despite the team surviving and racing in the 2015 Formula
One season . During the 2015 -- 16 season , Waitrose was on the back of the home shirt whilst Euro Cake was on the back of the away shirt , meanwhile Legend
Alliance sponsored the shorts for the season . Waitrose and Euro Cake sponsored the home and away kits respectively again for the 2016 -- 17 season . Cherwell
Software took sponsorship of the back of the home shirt for the 2017 -- 18 season while Euro Cake sponsored the back of the away shirt again for the third
consecutive season . Ownership and finances ( edit ) Reading Football Club ownership structure : 75 % Owned by Renhe Sports Management Ltd , 100 % owned by Xiu
Li Dai and Yongge Dai . 25 % Owned by Narin Niruttinanon Reading F.C.
</item 3>

<item 4>
Reading F.C.
A board meeting the following year decided that the move would not be possible , as `` there was no chance of a move to the ground near to the GWR railway
stations due to the actions of the Great Western Railway '' . The Madejski Stadium has been Reading 's home ground since 1998 In 1994 , the Taylor Report made
an all - seater stadium compulsory in the top two divisions ( the Premier League and the first division ) . Reading were champions of the second division in
1994 , and were promoted to the first division . Reading became subject to the Taylor requirements , though converting Elm Park to an all - seater stadium would
have been impractical . Instead , a location in Smallmead ( to the south of the town ) was identified as the site for a new stadium . The former council
landfill site was bought for £ 1 , with further conditions that the development of the stadium would include part - funding of the A33 relief road . Expansion
of the club 's home would also allow alternative commercial ventures ( particularly leisure facilities ) and shared use with other teams ( such as rugby union
clubs Richmond and London Irish ) .
</item 4>

<item 5>
Reading F.C.
Jump up ^ `` Elm Park Reading '' . Old Football Grounds . Archived from the original on 30 June 2009 . Retrieved 24 January 2012 . Jump up ^ `` The Reading FC
Tour of Italy 1913 '' . November 2002 . Archived from the original on 11 October 2012 . Retrieved 22 August 2006 . Jump up ^ `` Season 1991 -- 92 '' . Royals '
Record . Retrieved 7 May 2012 . Jump up ^ `` Walsall break Reading hearts '' . BBC Sport . BBC . 27 May 2001 . Retrieved 7 May 2012 . Jump up ^ `` Pardew free
to join Hammers '' . BBC Sport . BBC . 18 September 2003 . Retrieved 7 May 2012 . Jump up ^ `` Coppell seals Reading deal '' . BBC Sport . BBC . 9 October 2003
. Retrieved 7 May 2012 . Jump up ^ `` Championship Table 2005 - 06 '' . football365.
</item 5>

<item 6>
Reading F.C.
managers Women 's team ( edit ) Main article : Reading F.C. Women In May 2006 , Reading launched the Reading FC Women 's team . They used to play in the FA
Premier League Southern Division . From 2014 , Reading FC Women played in the FA Women 's Super League 2 until they won promotion to the FA Women 's Super
League 1 in 2015 after winning the league . Honours ( edit ) For more details on this topic , see List of Reading F.C. records and statistics . English 2nd tier
: Winners : ( 2 ) 2006 , 2012 Runners Up : ( 1 ) 1995 English 3rd tier : Winners : ( 3 ) 1926 , 1986 , 1994 Runners Up : ( 5 ) 1932 , 1935 , 1949 , 1952 ,
</item 6>

<item 7>
Reading F.C.
Retrieved on 17 July 2013 . Jump up ^ HOW SOUTH GEORGIA UNITED BECAME A READING FC AFFILIATE CLUB . South Georgia United . Retrieved on 5 June 2014 .
Bibliography ( edit ) Digby , Bob ( 2001 ) . It 's a World Thing . Oxford , Oxfordshire : Oxford University Press . ISBN 978 - 0 - 19 - 913428 - 1 . Retrieved 2
June 2011 . Yeo , Stephen ( 1976 ) . Religion and Voluntary Organisations in Crisis . Abingdon , Oxfordshire : Taylor & Francis . ISBN 978 - 0 - 85664 - 017 - 9
. Retrieved 1 June 2011 . External links ( edit ) Wikimedia Commons has media related to Reading F.C. . Official website Supporters ' Trust At Reading Reading
F.C.
</item 7>

<item 8>
Reading F.C.
Reading were promoted to English football 's top division for the first time in their history . The 2006 -- 07 season saw Reading make their first appearance in
the top flight of English football . Reading defied pre-season predictions of relegation to finish the season in eighth place with 55 points . Reading turned
down the chance to play in the UEFA Intertoto Cup . In the run up to their second season in the Premier League , Reading took part in the 2007 Peace Cup in
South Korea . This second season was less successful , however , and Reading were relegated back to the Championship . Reading started the 2008 -- 09 season
with a 15 match unbeaten home run . They finished fourth and qualify for the play - offs , where they lost to Burnley in the semi-final . Manager Steve Coppell
resigned just hours after the game , replaced by Brendan Rodgers . Rodgers left the club by mutual consent on 16 December 2009 and Brian McDermott made
caretaker manager the same day .
</item 8>

<item 9>
Graph query row:
club: Reading Football Club
owner: Dai Yongge
relationship: RELATED_TO
role: majority owner
relation: None
relationship_detail: None
fact: None
context: None
</item 9>

<item 10>
Reading F.C.
2006 -- 07 LMA Championship Manager of the Year Brian McDermott 2011 -- 12 Affiliated clubs ( edit ) Albion Hurricanes FC ( 2010 -- present ) Boreham Wood (
2012 -- present ) Charlotte United FC ( 2007 -- present ) Ernakulam Eagles ( 2013 -- present ) Galatasaray ( 2013 -- present ) Ocean City Nor'easters ( 2008 --
present ) South Georgia United ( 2008 -- present ) References ( edit ) Jump up ^ `` Madejski Stadium information '' . readingfc.co.uk . Retrieved 14 April 2011
. ^ Jump up to : `` The History of Reading Football Club '' . readingfc.co.uk. 2 May 2010 . Archived from the original on 4 February 2010 . Retrieved 29
November 2010 . Jump up ^ Discover gems of our heritage Archived 7 March 2012 at the Wayback Machine. , Reading Chronicle , 10 September 2009 . Jump up ^ `` Elm
Park Reading '' . Old Football Grounds .
</item 10>

<item 11>
Reading F.C.
internationals Former players ( edit ) Main article : List of Reading F.C. players Club officials ( edit ) Board of Directors & Senior Club Staff Chief
Executive : Ron Gourlay Commercial Director : Adam Benson Club Secretary : Sue Hewett Financial Controller : Bryan Stabler Directors : Sir John Madejski ( Co
Chairman ) , Sasima Srivikorn ( Co Chairwoman ) , Nigel Howe , Narin Niruttinanon , Sumrith Thanakarnjanasuth , Taweesuk Srisumrid and Theekharoj Piamphongsarn
Management team Director of Football : Brian Tevreden First Team Manager : Jaap Stam Assistant Manager : Andries Ulderink & Said Bakkati First Team Coach :
Michael Gilkes Goalkeeping Coach : Dave Beasant First Team Sports Scientist : Tristan Baker First Team Physio : Jon Urwin Academy Manager : Lee Herron Assistant
Academy Manager : David Dodds Academy Loan Manager : Mikele Leigertwood Kit Manager : Stewart Bannister First Team Head Scout : Steve Shorey Masseur : Dan
Buchanan Managers ( edit ) Main article : List of Reading F.C.
</item 11>

<item 12>
Reading F.C.
In the 2010 -- 11 FA Cup , Reading reached the quarter - final , where they lost 1 -- 0 to Manchester City at Etihad Stadium , Reading eventually finished fifth
in the Championship to qualify for the division 's play - offs . After beating Cardiff City in the semi-finals , they lost 4 -- 2 to Swansea City in the final
at Wembley . In the 2011 -- 12 season , a streak of good form in the second half of the season , ensured promotion to the Premier League on 17 April 2012 with 1
-- 0 home win against Nottingham Forest . McDermott led Reading to their first Premier League win of the 2012 -- 13 season on 17 November 2012 at their 11th
attempt , defeating Everton 2 -- 1 at home . On 11 March 2013 , however , he left his position at Reading . Nigel Adkins was then appointed as manager , though
he was unable to save them from relegation after drawing Queens Park Rangers 0 -- 0 on 28 April 2013 at Loftus Road .
</item 12>

<item 13>
Reading F.C.
. Official website Supporters ' Trust At Reading Reading F.C. on BBC Sport : Club news -- Recent results -- Upcoming fixtures Reading Football Club Current
season Under - 21s & Academy Records & Statistics Honours History History Seasons Thames Valley Royals proposal Grounds Elm Park ( 1896 -- 1998 ) Madejski
Stadium ( 1998 -- present ) People Managers Players with 1 -- 24 appearances 25 -- 99 appearances 100 + appearances Internationals Player of the Season Notable
matches Level 2 play - off finals 1995 2011 2017 Level 3 play - off finals Full Members ' Cup finals 1988 Other matches Portsmouth 7 -- 4 Reading Related
articles Hob Nob Anyone ? Supporters ' Trust At Reading Reading Women Marussia F1 Book : Reading F.C. Category : Reading F.C. Portal : Association football
Commons : Reading F.C. Reading F.C. seasons 1940 -- 41 1941 -- 42 1942 -- 43 1943 -- 44 1944 -- 45 1945 -- 46 1946 -- 47 1947 -- 48 1948 -- 49
</item 13>

<item 14>
Reading F.C.
records and statistics Reading 's progress through the English football league system from 1920 to present . Reading hold the record for the number of
successive league wins at the start of a season , with a total of 13 wins at the start of the 1985 -- 86 Third Division campaign and also the record for the
number of points gained in a professional league season with 106 points in the 2005 -- 06 Football League Championship campaign . Reading finished champions of
their division on both of these occasions . The club 's largest win was a 10 -- 2 victory over Crystal Palace on 4 September 1946 in the Football League Third
Division South . Reading 's heaviest loss was an 18 -- 0 defeat against Preston North End in the FA Cup 1st round on 27 January 1894 .
</item 14>

<item 15>
Reading F.C.
25 % Owned by Narin Niruttinanon Reading F.C. Directors : Xiu Li Dai , Yongge Dai , Ronald Gourlay , Narin Niruttinanon , Nigel Howe Players ( edit ) As of 8
January 2018 First - team squad ( edit ) Note : Flags indicate national team as defined under FIFA eligibility rules . Players may hold more than one non-FIFA
nationality . No . Position Player GK Vito Mannone DF Chris Gunter MF Joey van den Berg 5 DF Paul McShane ( captain ) 6 DF Liam Moore 7 MF Roy Beerens 8 MF
George Evans 9 FW Joseph Mendes 10 MF John Swift 11 DF Jordan Obita 12 MF Garath McCleary 14 FW Sone Aluko 15 MF Callum Harriott 16 MF David Edwards 17 FW Modou
Barrow 18 FW Yann Kermorgant 19 MF Leandro Bacuna No .
</item 15>

<item 16>
Reading F.C.
The appointment of Mark McGhee as player - manager , shortly after the takeover by John Madejski , in 1991 saw Reading move forward . They were crowned
champions of the new Division Two in 1994 . Thirty - five - year - old striker Jimmy Quinn was put in charge of the first team alongside midfielder Mick Gooding
and guided Reading to runners - up in the final Division One table -- only to be denied automatic promotion because of the streamlining of the Premier League ,
from 22 teams to 20 . In 1995 , Reading had eased past Tranmere Rovers in the play - off semi-finals and looked to have booked their place in the Premier League
only to lose against Bolton Wanderers in the final . Quinn and Gooding 's contracts were not renewed two years later after Reading had slid into the bottom half
of Division One . Their successor , Terry Bullivant , lasted less than one season before being sacked in March 1998 .
</item 16>

<item 17>
Reading F.C.
The early matches were played at Reading Recreation Ground , and later the club held fixtures at Reading Cricket Ground , Coley Park and Caversham Cricket
Ground . The switch to professionalism in 1895 resulted in the need for a bigger ground and , to this end , the club moved again , to the purpose - built Elm
Park on 5 September 1896 . In 1913 , Reading had a successful tour of Italy , prompting the leading sports newspaper Corriere della Sera to write `` without
doubt , Reading FC are the finest foreign team seen in Italy '' . The team from the 1926 -- 27 season Reading were elected to the Football League Third Division
South of the Football League in 1920 . Reading 's best performance in the FA Cup came in 1926 -- 27 when they lost to eventual winners Cardiff City at
Wolverhampton in the semi-final , a placement the club would not match again until 2015 , when they lost to holders Arsenal in the semi-final . Reading lost
their place in Division Two in May 1931 , and remained in Third Division South until the outbreak of World War II .
</item 17>

<item 18>
Reading F.C.
Reading then finished eighth in the 2006 -- 07 Premier League , their first ever season as a top flight club . Contents ( hide ) 1 History 2 Crest and colours 3
Stadium 4 Support 4.1 Rivalries 5 Sponsorship 5.1 Additional kit sponsors 6 Ownership and finances 7 Players 7.1 First - team squad 7.2 Under - 23 squad 7.3
Under - 18 squad 7.4 Out on loan 8 Records and statistics 8.1 Notable players 8.2 Player of the season 8.3 International players 8.4 Former players 9 Club
officials 10 Managers 11 Women 's team 12 Honours 12.1 Managerial 13 Affiliated clubs 14 References 15 Bibliography 16 External links History ( edit ) Main
article : History of Reading F.C. See also : Thames Valley Royals proposal Reading were formed on 25 December 1871 , following a public meeting at the Bridge
Street Rooms organised by the future club secretary Joseph Edward Sydenham .
</item 18>

<item 19>
Reading F.C.
Reading FC - Wikipedia Reading FC Jump to : navigation , search Not to be confused with Reading F.C. Women . Reading Full name Reading Football Club Nickname (
s ) The Royals Founded 1871 ; 147 years ago ( 1871 ) Ground Madejski Stadium Ground Capacity 24,161 Owner Dai Yongge and Dai Xiuli ( majority ) Chairman Sir
John Madejski Manager Jaap Stam League Championship 2016 -- 17 Championship , 3rd Website Club website Home colours Away colours Current season Reading Football
Club ( / ˈrɛdɪŋ / ( listen ) RED - ing ) is a professional association football club based in Reading , Berkshire , England . The team play in the Championship
, the second tier of English football . Reading are nicknamed The Royals , due to Reading 's location in the Royal County of Berkshire , though they were
previously known as The Biscuitmen , due to the town 's association with Huntley and Palmers .
</item 19>

<item 20>
Reading F.C.
Elm Park was Reading 's stadium for 102 years , pictured in 1981 In 1889 , Reading were unable to continue playing at Coley Park as WB Monck ( the local squire
) no longer allowed football due to `` rowdyism ( by ) the rougher elements '' . With club membership exceeding 300 by the time the club went professional in
1895 , Reading required a proper ground . A meeting the following year determined that funding would be difficult . £ 20 was donated by JC Fidler , on the
proviso that `` no liquors were to be sold '' on site . The rest of the cost was financed through donations by wealthy supporters , as well as one large
individual donation . A former gravel pit in West Reading was identified as the site . The first game at Elm Park was held on 5 September 1896 between Reading
and A Roston Bourke 's XI . The visitors were a scratch team from Holloway College . £ 44 was taken on the gate , with an attendance of approximately 2,500 . In
1908 , the club 's annual general meeting proposed moving to a new ground near Reading railway station .
</item 20>
=== END ITEM id=0c5b1c83053b23b8 ===

=== ITEM id=f2c4c92654a53fac ===
Gold sentences and facts:
Sentence 0: Douglas Irving Pederson ( born January 31 , 1968 ) is an American football coach who is currently the head coach of the Philadelphia Eagles of the National Football League ( NFL ) . He served as the offensive coordinator of the Kansas City Chiefs from 2013 -- 2015 . He spent most of his playing career as a member of the Green Bay Packers , serving as a backup quarterback to Brett Favre and holder on placekicks , and winning Super Bowl XXXI with the team over the New England Patriots . He was also a backup to Dan Marino as a member of the Miami Dolphins , and a starting quarterback for the Eagles and Cleveland Browns .
  Fact 0.0: Douglas Irving Pederson was born on January 31, 1968.
  Fact 0.1: Douglas Irving Pederson is an American football coach.
  Fact 0.2: Douglas Irving Pederson is currently the head coach of the Philadelphia Eagles.
  Fact 0.3: The Philadelphia Eagles are a team of the National Football League (NFL).
  Fact 0.4: Douglas Irving Pederson served as the offensive coordinator of the Kansas City Chiefs from 2013 to 2015.
  Fact 0.5: Douglas Irving Pederson spent most of his playing career as a member of the Green Bay Packers.
  Fact 0.6: Douglas Irving Pederson served as a backup quarterback to Brett Favre with the Green Bay Packers.
  Fact 0.7: Douglas Irving Pederson served as holder on placekicks with the Green Bay Packers.
  Fact 0.8: Douglas Irving Pederson won Super Bowl XXXI with the Green Bay Packers over the New England Patriots.
  Fact 0.9: Douglas Irving Pederson was also a backup to Dan Marino as a member of the Miami Dolphins.
  Fact 0.10: Douglas Irving Pederson was a starting quarterback for the Philadelphia Eagles.
  Fact 0.11: Douglas Irving Pederson was a starting quarterback for the Cleveland Browns.

Retrieved items:
<item 1>
Doug Pederson
-- 2008 ) Head coach Philadelphia Eagles ( 2009 -- 2010 ) Offensive quality control coordinator Philadelphia Eagles ( 2011 -- 2012 ) Quarterbacks coach Kansas
City Chiefs ( 2013 -- 2015 ) Offensive coordinator Philadelphia Eagles ( 2016 -- present ) Head coach Career highlights and awards As player Super Bowl champion
( XXXI ) As coach Super Bowl champion ( LII ) Career NFL statistics Pass attempts : 522 Pass completions : 286 Percentage : 54.7 TD -- INT : 12 -- 19 Passing
yards : 2,762 Passer rating : 62.3 Player stats at NFL.com Head coaching record Regular season : 20 -- 12 (. 625 ) Postseason : 3 -- 0 ( 1.000 ) Career : 23 --
12 (. 657 ) Coaching stats at PFR Douglas Irving Pederson ( born January 31 , 1968 ) is an American football coach who is currently the head coach of the
Philadelphia Eagles of the National Football League ( NFL ) . He served as the offensive coordinator of the Kansas City Chiefs from 2013 -- 2015 .
</item 1>

<item 2>
Doug Pederson
Doug Pederson - wikipedia Doug Pederson Jump to : navigation , search Not to be confused with Doug Peterson . Doug Pederson Pederson in 2016 Philadelphia Eagles
Position : Head coach Born : ( 1968 - 01 - 31 ) January 31 , 1968 ( age 50 ) Bellingham , Washington Height : 6 ft 3 in ( 1.91 m ) Weight : 221 lb ( 100 kg )
Career information High school : Ferndale ( WA ) College : Northeast Louisiana Undrafted : 1991 Career history As player : Miami Dolphins ( 1991 ) * New York /
New Jersey Knights ( 1992 ) Miami Dolphins ( 1992 -- 1994 ) Carolina Panthers ( 1995 ) * Rhein Fire ( 1995 ) Miami Dolphins ( 1995 ) Green Bay Packers ( 1995 --
1998 ) Philadelphia Eagles ( 1999 ) Cleveland Browns ( 2000 ) Green Bay Packers ( 2001 -- 2004 ) * Offseason and / or practice squad member only As coach :
Calvary Baptist Academy ( 2005 -- 2008 ) Head coach Philadelphia Eagles ( 2009 -- 2010 ) Offensive quality
</item 2>

<item 3>
Doug Pederson
After spending the 1991 season as a free agent , the New York / New Jersey Knights of the World League of American Football ( WLAF ) drafted him in the fifth
round for the first pool of draft - eligible players on February 4 , 1992 . The second pool , which was drafted from on February 20 , consisted of players
allocated by NFL teams to the league . He was the backup quarterback to Reggie Slack with the Knights from March to May 1992 . After the WLAF season finished ,
he was re-signed by the Dolphins on June 2 , 1992 . Pederson spent 1992 training camp with the Dolphins , before being released during final roster cuts again .
He was subsequently re-signed to the team 's practice squad , where he practiced on the scout team until he was waived on October 8 , 1992 . He was re-signed by
the Dolphins after the season on March 3 , 1993 . After his third training camp with the Dolphins , he was waived again on August 31 , 1993 .
</item 3>

<item 4>
Doug Pederson
Pederson was able to steer the Dolphins to the win . Pederson also served as the backup to recently acquired Steve DeBerg for the three games Mitchell missed
with injury . He briefly entered a week 14 game against the New York Giants while DeBerg was receiving stitches on his face . Mitchell returned as the Dolphins
' starter after week 15 , and Pederson was released in favor of backup DeBerg and third - string quarterback Hugh Millen on December 16 , 1993 . Pederson
re-signed with the Dolphins on April 16 , 1994 , after the season ended . He spent the entire 1994 season on the Dolphins ' active roster as the third - string
quarterback behind Marino and Bernie Kosar . On February 15 , 1995 , Pederson was selected by the Carolina Panthers in the twenty - second round of the NFL
Expansion Draft , after being placed on the Dolphins ' available players list on January 19 , but was released on May 24 , 1995 . He returned to the World
League after his release , playing with Rhein Fire . Pederson re-signed with the Dolphins again in June 1995 .
</item 4>

<item 5>
Doug Pederson
Pederson started as the third quarterback behind Couch and Spergon Wynn , until Couch suffered a season - ending injury in week 7 . Pederson started the next
six games , posting a 1 -- 5 record . In a week 13 game against the Baltimore Ravens , he was knocked out of the game with bruised ribs and replaced with Wynn .
Wynn started the next week against the Jacksonville Jaguars , but he suffered a season - ending injury and Pederson replaced him . Pederson returned for the
final two games of the season , losing both , including a 35 -- 24 loss to his former team , the Eagles , and a 24 -- 0 shutout loss to the Tennessee Titans .
Pederson was released after the season on February 22 , 2001 . Green Bay Packers ( second stint ) ( edit ) The Packers re-signed Pederson to a one - year
contract on March 13 , 2001 , to replace backup Matt Hasselbeck , who was traded to the Seattle Seahawks . Pederson was the primary backup to Favre for the
entire 2001 season , and was the primary placekick holder in every game .
</item 5>

<item 6>
Doug Pederson
He spent most of his playing career as a member of the Green Bay Packers , serving as a backup quarterback to Brett Favre and holder on placekicks , and winning
Super Bowl XXXI with the team over the New England Patriots . He was also a backup to Dan Marino as a member of the Miami Dolphins , and a starting quarterback
for the Eagles and Cleveland Browns . In his second season as the Eagles ' head coach , Pederson won Super Bowl LII ( also against the Patriots ) , marking the
first Super Bowl title in franchise history . He also became just the fourth person , after Mike Ditka , Tom Flores , and Tony Dungy to win a Super Bowl as both
a player and head coach . Contents ( hide ) 1 Playing career 1.1 Early years 1.2 Professional 1.2. 1 Miami Dolphins 1.2. 2 First stint with Packers 1.2. 3
Philadelphia Eagles 1.2. 4 Cleveland Browns 1.2.
</item 6>

<item 7>
Doug Pederson
3 Philadelphia Eagles 1.2. 4 Cleveland Browns 1.2. 5 Green Bay Packers ( second stint ) 2 Coaching career 2.1 High school 2.2 NFL assistant coaching positions
2.3 NFL head coach 2.4 Head coaching record 2.5 Coaching tree 3 Personal life 4 References 5 External links Playing career ( edit ) Early years ( edit )
Pederson was born in Bellingham , Washington , in 1968 . He attended Ferndale High School in nearby Ferndale , Washington , and was an All - State selection in
football , basketball , and baseball . After high school he graduated from Northeast Louisiana University , where he was quarterback from 1987 through 1990 . He
still holds multiple passing records at the school . Professional ( edit ) Miami Dolphins ( edit ) Pederson originally signed as a rookie free agent by the
Miami Dolphins on May 1 , 1991 , out of Northeast Louisiana University ( now University of Louisiana at Monroe ) in Monroe , Louisiana . He was waived on August
17 , 1991 , before the start of the regular season .
</item 7>

<item 8>
Doug Pederson
Jump up ^ Smith , Timothy W. ( May 17 , 1992 ) . `` Football ; Knights Do Their Part but Ca n't Gain Playoff Berth '' . The New York Times . Retrieved 2017 - 08
- 06 . Jump up ^ `` Transactions '' . The Dispatch . June 2 , 1992 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' . The New York Times . October 8 ,
1992 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Sports Today '' . The Buffalo News . March 3 , 1993 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' .
The New York Times . August 31 , 1993 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' . The New York Times . September 1 , 1993 . Retrieved 2017 - 08
- 06 . Jump up ^ `` Doug Pederson '' . NFL.com .
</item 8>

<item 9>
Doug Pederson
Stan Humphries ( 1986 -- 1987 ) Doug Pederson ( 1987 -- 1990 ) Wendal Lowrey ( 1991 -- 1992 ) Robert Cobb ( 1993 ) Raymond Philyaw ( 1993 -- 1996 ) Daniel
Jeremiah ( 1997 ) Andre Vige ( 1998 ) Andy Chance ( 1999 -- 2001 ) Steven Jyles ( 2002 -- 2005 ) Kinsmon Lancaster ( 2006 -- 2008 ) Trey Revell ( 2007 -- 2009 )
Cody Wells ( 2009 , 2012 ) Kolton Browning ( 2010 -- 2013 ) Brayle Brown ( 2013 ) Pete Thomas ( 2014 ) Garrett Smith ( 2015 -- 2017 ) Earnest Carrington ( 2015
) Will Collins ( 2016 ) Caleb Evans ( 2016 -- 2017 ) 1987 Northeast Louisiana Indians football -- NCAA Division I - AA national champions Teddy Garcia Jackie
Harris Stan Humphries Doug Pederson Head coach : Pat Collins Assistant coaches : Rickey Bustle Chris Scelfo Green Bay Packers Super Bowl XXXI champions 4 Brett
Favre
</item 9>

<item 10>
Doug Pederson
The New York Times . December 9 , 2000 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Quarterback Doug Pederson officially rejoins Packers , reports Monday ; Horacek
also added '' . packers.com . March 13 , 2001 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Packers Re-Sign QB Doug Pederson '' . packers.com. April 29 , 2003 .
Retrieved 2017 - 08 - 06 . Jump up ^ `` Giants release Collins , focus search for backup on O'Donnell '' . Buffalo News . April 29 , 2004 . Retrieved 2017 - 08
- 06 . Jump up ^ `` Packers cut former No. 1 pick Tim Couch '' . ESPN.com . September 5 , 2004 . Retrieved 2017 - 08 - 06 . Jump up ^ Stapleton , Arnie (
October 4 , 2004 ) . `` Packers Suffer A Giant Loss '' . The Washington Post .
</item 10>
=== END ITEM id=f2c4c92654a53fac ===

=== ITEM id=d928a4c9afb9b3ba ===
Gold sentences and facts:
Sentence 0: Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.
  Fact 0.0: Guitar World is a monthly music magazine.
  Fact 0.1: Guitar World is devoted to guitarists.
  Fact 0.2: Guitar World has been published since July 1980.
Sentence 1: Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.
  Fact 1.0: Golf Digest is a monthly golf magazine.
  Fact 1.1: Golf Digest is published by Condé Nast Publications.
  Fact 1.2: Golf Digest is published in the United States.
Sentence 2:  The magazine started in 1950, and was sold to The New York Times Company in 1969.
  Fact 2.0: The magazine started in 1950.
  Fact 2.1: The magazine was sold to The New York Times Company in 1969.
Sentence 3:  The headquarters of "Golf Digest" is in Des Moines, Iowa.
  Fact 3.0: The headquarters of Golf Digest is in Des Moines, Iowa.

Retrieved items:
<item 1>
Hänt Bild (Swedish weekly, 2003–, Aller); Hänt Extra (Swedish celebrity/youth weekly); Girlfriends (lesbian culture, 1993–2006); Rap-Up (hip-hop/R&B quarterly,
2001–); Sculptural Pursuit (quarterly art); DIVA (UK lesbian monthly, 1994–); Elle (global fashion/lifestyle, founded 1945); Girls’ Life (US teen, 1994–
</item 1>

<item 2>
Adventist World
Adventist World is a monthly international magazine of the Seventh-day Adventist Church published by the Review and Herald Publishing Association.

 Editors are based in Silver Spring, Maryland and Seoul, Korea.
</item 2>

<item 3>
The entries cover magazines, journalists, writers, and the meaning of “review.” Children’s titles include bimonthly Jack and Jill and National Wildlife
Federation nature magazines Ranger Rick, Ranger Rick Jr., and Ranger Rick Cub. Women’s magazines include Macedonian Tea Moderna and Danish ALT for Damerne.
Other publications range from Adventist Review and conservative National Review to the Human Life Review, Henry James Review, and defunct American Mercury and
Insurgent49. Profiles include Rosie O’Donnell
</item 3>

<item 4>
Football World
Football World, later renamed "Athletic World", was an American magazine devoted to the coverage of inter-collegiate sports.

 Its masthead described it as "A Magazine With a Mission to Serve the College Man," a publication "devoted to Inter-collegiate Athletics and sports of Amateur
standing only."

 It was founded in 1921 by J. D. Fetzer.

 The name of the magazine was later changed to "Athletic World" as the coverage extended to a broader range of sports, including women's swimming.

 Unlike other sports magazines of the era, which focused on promoting a healthy lifestyle, "Football World/Athletic World" celebrated the entertainment value of
sports with a special emphasis on the personalities of famous athletes.

 The magazine was renamed "Outing" in December 1924, reflecting a change in its focus.
</item 4>

<item 5>
World Soccer (magazine)
World Soccer is an English language football magazine published by IPC Media.

 The magazine was established in 1960.

 It specialises in the international football scene.

 Its regular contributing writers include Brian Glanville, Sid Lowe and Tim Vickery.

 "World Soccer" is a member of the European Sports Magazines (ESM), an umbrella group of similar magazines printed in other languages.

 Other members include "A Bola", "Don Balón", "Kicker", "La Gazzetta dello Sport" and "Sport Express".

 The members of this group elect a European "Team of the Month" and a European "Team of the Year".
</item 5>

<item 6>
Football Weekly is The Guardian’s football podcast: Mondays, with Thursday spin-off Football Weekly Extra; it aired daily during major tournaments from Euro
2008 to Euro 2016. Football World, founded in 1921, became Athletic World and then Outing in 1924. World Soccer, established in 1960, covers international
football and belongs to the European Sports Magazines group. TENNIS publishes eight issues yearly. Argentina’s El Gráfico, founded in 1919, is
</item 6>

<item 7>
Golf La Moraleja
It has 6,000 shareholder members.

 In 2013 it was voted the best golf course in Spain by Deporte & Business and in 2014, La Moraleja 3 was voted the second best golf course in Spain by the
American magazine Golf Digest.

 The Club has hosted competitions such as the World Cup of Golf, the Spanish Open or the Paddle Tennis World Championship.
</item 7>

<item 8>
Girls' Life (magazine)
Girls' Life is an American teen magazine.

 It was launched in 1994 by Monarch Services.

 The magazine is headquartered in Baltimore, Maryland.
</item 8>

<item 9>
Augusta National Golf Club
Augusta National Golf Club, located in Augusta, Georgia, is one of the most famous golf clubs in the world.

 Founded by Bobby Jones and Clifford Roberts on the site of the former Fruitland (later Fruitlands) Nursery, the course was designed by Jones and Alister
MacKenzie and opened for play in January 1933.

 Since 1934, it has played host to the annual Masters Tournament, one of the four major championships in professional golf, and the only major played each year
at the same course.

 It was the number one ranked course in "Golf Digest"<nowiki>'</nowiki>s 2009 list of America's 100 greatest courses and is currently the number ten ranked
course on "Golfweek Magazine"' s 2011 list of best classic courses in the United States, in terms of course architecture.
</item 9>

<item 10>
Girlfriends (magazine)
Girlfriends was a women's magazine that provided critical coverage of culture, entertainment and world events from a lesbian perspective.

 It was founded by Jacob Anderson-Minshall, Diane Anderson-Minshall and Heather Findlay.

 It also offered relationship, health and travel advice.

 Published monthly from San Francisco since 1993, it was distributed nationwide by Disticor.

 It had the same publisher as lesbian erotica magazine "On Our Backs", but distanced itself from its pornographic counterpart by refusing to carry sexual ads.

 "Girlfriends" magazine ceased publication in 2006.
</item 10>

<item 11>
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
</item 11>

<item 12>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 12>

<item 13>
Jim Geraghty
Jim Geraghty is a conservative blogger and regular contributor to "National Review Online" and "National Review".

 In addition to writing columns for "National Review", Geraghty also blogs for National Review Online and is a former reporter for States News Service.
</item 13>

<item 14>
Esquire (magazine)
Esquire is an American men's magazine, published by the Hearst Corporation in the United States.

 Founded in 1933, it flourished during the Great Depression under the guidance of founders Arnold Gingrich, David A. Smart and Henry L. Jackson.
</item 14>

<item 15>
Sheshan Golf Club
Sheshan Golf Club () is the first premier private golf club in Shanghai, China.

 Founded in 2004, the 18 hole golf course plays to a par of 72 and is designed by Nelson and Haworth Design, and spans over 7,266 yards (6,531 meters).

 Every year, the club plays host to the WGC-HSBC Champions, and is currently the only club to host the Championship.

 Sheshan Golf Club was awarded the Best Golf Course in China by "Golf Digest" in 2013 and currently tops of the list of Top Clubs in China by "Golf Magazine".
</item 15>

<item 16>
Ranger Rick
Ranger Rick, originally Ranger Rick's Nature Magazine, is a children’s nature magazine that is published by the United States National Wildlife Federation.

 The magazine offers feature articles and activities for children, ages 7 and up, in order to spark their interest in the outdoors and become more actively
involved in the environment.

 The magazine's primary intention is to instill a passion for nature and promote activity outdoors.

 NWF also publishes two companion magazines, "Ranger Rick Jr.", which is aimed at ages 4–7, and "Ranger Rick Cub", which is aimed at kids 0–4 years old.)
</item 16>

<item 17>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 17>

<item 18>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 18>

<item 19>
Guitar World
Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.

 It contains original interviews, album and gear reviews, and guitar and bass tablature of approximately five songs each month.

 The magazine is published 13 times per year (12 monthly issues and a holiday issue).

 Formerly owned by Harris Publications, Future US bought the magazine in 2003.

 In 2012, NewBay Media bought the Music division of Future US.

 The latter company also published a spin-off title, Guitar Legends, each issue of which typically combined past articles from "Guitar World" under a specific
theme.
</item 19>

<item 20>
El Gráfico
El Gráfico is a classic monthly Argentine sports magazine.

 The magazine was originally published as a weekly newspaper in May 1919, and then turned to a sports magazine exclusively.

 It has been scheduled monthly from 2002.

 "El Gráfico" is one of the most regarded sports magazines not only in Argentina but in Latin America.

 The magazine was nicknamed "La Biblia del deporte" ("The Bible of sports") due to its chronicles, notable journalists and collaborators and its photography.
</item 20>
=== END ITEM id=d928a4c9afb9b3ba ===

=== ITEM id=b24ef3f6e5bef4bd ===
Gold sentences and facts:
Sentence 0:  It plays during the opening sequence and was composed by Danny Elfman in 1989, after series creator Matt Groening approached him requesting a retro-style theme.
  Fact 0.0: The referenced piece plays during the opening sequence.
  Fact 0.1: Danny Elfman composed the piece in 1989.
  Fact 0.2: Danny Elfman composed the piece after Matt Groening approached him.
  Fact 0.3: Matt Groening is the series creator.
  Fact 0.4: Matt Groening requested a retro-style theme.
Sentence 1:  Clausen has scored or orchestrated music for more than 30 films and television shows, including "Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's Day Off".
  Fact 1.0: Clausen has scored or orchestrated music for more than 30 films and television shows.
  Fact 1.1: Clausen has scored or orchestrated music for 'Moonlighting'.
  Fact 1.2: Clausen has scored or orchestrated music for 'The Naked Gun'.
  Fact 1.3: Clausen has scored or orchestrated music for 'ALF'.
  Fact 1.4: Clausen has scored or orchestrated music for 'Ferris Bueller's Day Off'.

Retrieved items:
<item 1>
Batman (score)
Batman: Original Motion Picture Score is the score album for the 1989 film "Batman" by Danny Elfman.

 According to the "Batman" DVD Special Edition, Elfman said that producer Jon Peters was not sure about him as a composer until Tim Burton made him play the
main titles.

 Elfman admitted he was stunned when Peters announced that the score would be released on its own album, as releasing a separate score album for a film was
something that was rarely done in the 1980s.

 Elfman's "The Batman Theme" went on to become an iconic piece.

 It served as the basis for the theme music of "", which premiered in 1992, although this was later changed.

 Some parts of the Elfman score are also heard in "", "" and "".

 Parts are also played in the queue, and on the station platform of Batman the Ride at various Six Flags theme parks.
</item 1>

<item 2>
The Simpsons Theme
"The Simpsons" Theme", also referred to as "The Simpsons" Main Title Theme" in album releases, is the theme music of the animated television series "The
Simpsons".

 It plays during the opening sequence and was composed by Danny Elfman in 1989, after series creator Matt Groening approached him requesting a retro-style
theme.

 The piece, which took 3 days, 2 hours, 48 minutes, and 19 seconds to create, has been noted by Elfman as the most popular of his career.

 The theme, as used for the opening sequence, was re-arranged during season 2, and the current arrangement by Alf Clausen was introduced at the beginning of the
third season.
</item 2>

<item 3>
Jimmy Bryant (singer)
James Howard Bryant (born June 2, 1929) is a singer, arranger and composer.

 He is most well known for providing the singing voice of Tony (played onscreen by Richard Beymer) in the 1961 film musical "West Side Story".

 While he received no screen credit, he states that Beymer was "a nice guy, and every time he did an interview he would mention my name."

 He also sang for James Fox in the 1967 film musical "Thoroughly Modern Millie", and sang in "The Telephone Hour" number in "Bye Bye Birdie".

 He also sang in the group that performed the theme song of the TV series "Batman".
</item 3>

<item 4>
Romeo and Juliet (1968 film soundtrack)
The soundtrack for the 1968 film "Romeo and Juliet" was composed and conducted by Nino Rota.

 It was originally released as a vinyl record, containing nine entries, most notably the song "What Is a Youth", composed by Nino Rota, written by Eugene Walter
and performed by Glen Weston.

 The music score won a Silver Ribbon award of the Italian National Syndicate of Film Journalists in 1968 and was nominated for two other awards (BAFTA Award for
Best Film Music in 1968 and Golden Globe Award for Best Original Score in 1969).
</item 4>

<item 5>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 5>

<item 6>
Angelo Badalamenti
Angelo Badalamenti (born March 22, 1937) is an American composer, best known for his work scoring films for director David Lynch, notably "Blue Velvet", the
"Twin Peaks" saga (1990–1992, 2017), "The Straight Story" and "Mulholland Drive".

 Badalamenti received the 1990 Grammy Award for Best Pop Instrumental Performance for his ""Twin Peaks" Theme", and has received a Lifetime Achievement Award
from the World Soundtrack Awards and the Henry Mancini Award from the American Society of Composers, Authors and Publishers.
</item 6>

<item 7>
Diwa de Leon
Diwa de Leon is a composer, arranger and musician based in Manila, Philippines.

 He makes music mainly for television shows, films, and stage productions.

 His most notable work is his arrangement of GMA Network's "Survivor Philippines" theme music.

 His songs included in "Emir".

 He won the Cinema One Originals Best Musical Score award for his work on the film "Kolorete" and Best Music Score for "Kamera Obskura" at the 8th Cinemalaya
Independent Film Festival.

 He is also a founding member of the world music group Makiling.

 His first mainstream film project is Mamarazzi produced by Regal Films.
</item 7>

<item 8>
Batman (album)
Batman is the eleventh studio album by American recording artist Prince and the soundtrack album to the 1989 film "Batman".

 It was released on June 20, 1989 by Warner Bros.

 Records.

 As a Warner Bros. stablemate, Prince's involvement in the soundtrack was designed to leverage the media company's contract-bound talent as well as fulfill the
artist's need for a commercial (if not critical) revival.

 The result was yet another multi-platinum successful cross-media enterprise by Warner Bros., in the vein of "Purple Rain".

 The album was No. 1 on the "Billboard" albums chart for six consecutive weeks.

 It has sold over eleven million copies worldwide.

 In 2016, film critic Matt Zoller Seitz praised Prince's songs and music videos for "Batman", more so than the film itself, stating that his songs "suggest a
goofy, perverse, sensuous, somewhat introverted Batman film that so far we've never gotten from anyone", and arguing that Prince's music videos "are more
psychologically perceptive than any of the Batman films."
</item 8>

<item 9>
Return to Snowy River
Return to Snowy River is the original motion picture soundtrack from the 1988 film "The Man from Snowy River II".

 The soundtrack album is named after the American title for the film.
</item 9>

<item 10>
Michelangelo Sosnowitz
Michelangelo Sosnowitz (born August 21, 1973) is an American music composer.

 His works include ballet, musical theater, electronic and popular music, as well as commercial, television and film.

 His feature film scores include A Novel Romance, winner Best Film at the NYC International Independent Film Festival, the Dan Fogler directorial debut
Hysterical Psycho and the Deborah Kampmeier film Split.

 His original ballet 'Petrouchka' won Best Choreography at NYMF 2010.

 He wrote the opening theme music to The History Channel show Battles BC and original theme music for ENTV, Deadline Hollywood BlackTreeMedia and other PMC
programming.

 He also wrote the score and theme music to the Colin Quinn Web series COP SHOW.

 Original Off-Broadway musicals include Crazy Head Space and Love in the MIddle Ages.
</item 10>

<item 11>
Brian Ralston
Brian Ralston (born April 12, 1974) is a composer and musician living in Los Angeles.

 Ralston is a graduate of the University of Arizona and the USC Thornton School of Music Scoring for Motion Pictures and Television program.

 Brian's latest film is the 2017 drama Rose starring Cybill Shepherd, James Brolin and Pam Grier.

 In 2012 he scored the 20th Century Fox inspirational sports film Crooked Arrows, starring Brandon Routh, directed by Steve Rash.

 He has also composed music for the television series "Angel" (Season 4) and scores to the theatrical motion pictures "9/Tenths", directed by Bob Degus
("Pleasantville") starring Gabrielle Anwar, Henry Ian Cusick and Dave Ortiz, the Magnolia Pictures teen heist movie Graduation directed by Mike Mayer and
starring Adam Arkin, Shannon Lucio, Chris Marquette, Riley Smith and Chris Lowell, and the dramatic feature Don't Fade Away directed by Luke Kasdan, starring
Beau Bridges, Mischa Barton and Ryan Kwanten.
</item 11>

<item 12>
Batman (1989 film)
Batman is a 1989 American superhero film directed by Tim Burton and produced by Jon Peters and Peter Guber, based on the DC Comics character of the same name.

 It is the first installment of Warner Bros.' initial "Batman" film series.

 The film stars Michael Keaton as Bruce Wayne/Batman and Jack Nicholson as The Joker, alongside Kim Basinger, Robert Wuhl, Pat Hingle, Billy Dee Williams,
Michael Gough and Jack Palance.

 The film takes place early in the title character's war on crime, and depicts a battle with his arch-nemesis the Joker.
</item 12>

<item 13>
Disney's Adventures of the Gummi Bears
The show is well-remembered for its theme music, written by Michael and Patty Silversher and creation of "gummiberry juice" which was a type of magic potion,
granting abilities, which allowed them to bounce away from their hunters.

 The theme song was performed by Joseph Williams, son of composer John Williams and one-time lead singer of Toto.
</item 13>

<item 14>
Alf Clausen
Alf Heiberg Clausen (born March 28, 1941) is an American film and television composer.

 He is best known for his work scoring many episodes of "The Simpsons", of which he had been the sole composer between 1990 and 2017.

 Clausen has scored or orchestrated music for more than 30 films and television shows, including "Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's
Day Off".
</item 14>

<item 15>
Buddy Baker (composer)
Norman Dale "Buddy" Baker (January 4, 1918 – July 26, 2002) was an American composer who, together with Paul J. Smith, scored many Disney films, such as "The
Apple Dumpling Gang" in 1975, "The Apple Dumpling Gang Rides Again" in 1979, "The Shaggy D.A." in 1976, "The Many Adventures of Winnie the Pooh" in 1977, and
"The Fox and the Hound" in 1981.
</item 15>

<item 16>
James Dooley (composer)
James Michael "Jim" Dooley (born August 22, 1976 in New York City, New York) is an American film score composer.

 Dooley studied music at New York University, majoring in music composition.

 After finishing the university he moved to Los Angeles, where he studied music with prolific film score composers Christopher Young, Elmer Bernstein and
Leonard Rosenman.

 In 1999, he started working for Hans Zimmer as his chief technical assistant.

 He works in Santa Monica, in Hans Zimmer's film music studio Remote Control Productions (formerly "Media Ventures").

 He composed, arranged, and orchestrated music for films like "" and "The Da Vinci Code".

 He also composed music for "inFAMOUS 2", the Epic Mickey series and worked with Celldweller and Tarja Turunen.

 He released his debut album, "Veiled Nation", in 2013.
</item 16>

<item 17>
The Godfather Part II (soundtrack)
The Godfather Part II is the soundtrack from the movie of the same name, released in 1974 by ABC, and 1991 on compact disc by MCA.

 The original score was composed by Nino Rota and conducted by Carmine Coppola, who also provided source music for the film.

 Rota expands upon two of the three main themes from the first film: "The Godfather Waltz" and "Michael's Theme", while "The Love Theme" from the first film
makes a brief appearance during a flashback sequence ("Remember Vito Andolini").

 There are several new themes, including one for Kay (Diane Keaton), and two for young Vito (Robert De Niro): "The Immigrant Theme" and "The Tarantella",
introduced in "A New Carpet".
</item 17>

<item 18>
Larry Groupé
Lawrence Nash Groupé, born April 1957, best known as Larry Groupé, is an American film score composer for Immediate Music's offshoot label, Imperativa Records.

 Groupé has composed and orchestrated music for dozens of films and television programs.

 His most popular works include the score for Rod Lurie's movies "Deterrence" and "The Contender".

 Groupé has been nominated four times for an Emmy award, and won three.

 In 2004, he was nominated for an Emmy for the best original score for the TV series "Line of Fire".

 He later won Emmys for the score of the documentary film "," for the short subject film "Residue," about the US early involvement in Cambodia, and for .
</item 18>

<item 19>
The Godfather (soundtrack)
The Godfather is the soundtrack from the film of the same name, released in 1972 by Paramount Records, and in 1991 on compact disc by MCA.

 Unless noted, the cues were composed by Nino Rota and conducted by Carlo Savina (who was credited on the LP, but not the CD).

 The song "I Have but One Heart" is sung by Al Martino, who performed it in the film as character Johnny Fontane.
</item 19>

<item 20>
Around the World (1956 song)
"Around the World" was the theme tune from the 1956 movie "Around the World in 80 Days" In the film, only an instrumental version of the song appeared, although
the vocal version has become by far the better known one.

 The song was written by Harold Adamson and Victor Young; Young died in 1956, several weeks after the film's release and he received the Academy Award for Best
Music, Scoring of a Dramatic or Comedy Picture posthumously.

 Young's orchestral version was a #13 hit on the Billboard charts in 1957.

 The recording by Bing Crosby was the B-side of the Victor Young version in 1957, on Festival SP45-1274 in Australia, and was a joint charting success.
</item 20>
=== END ITEM id=b24ef3f6e5bef4bd ===
