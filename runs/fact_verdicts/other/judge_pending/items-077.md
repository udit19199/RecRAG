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

=== ITEM id=c6b2d65f5dcad581 ===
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
Bustle Chris Scelfo Green Bay Packers Super Bowl XXXI champions 4 Brett Favre 7 Kyle Wachholtz 9 Jim McMahon 13 Chris Jacke 17 Craig Hentrich 18 Doug Pederson
21 Craig Newsome 25 Dorsey Levens 27 Calvin Jones 28 Roderick Mullen 30 William Henderson 32 Travis Jervey 33 Doug Evans 34 Edgar Bennett 36 LeRoy Butler 37
Tyrone Williams 39 Mike Prior 40 Chris Hayes 41 Eugene Robinson 46 Michael Robinson 51 Brian Williams 52 Frank Winters 53 George Koonce 54 Ron Cox 55 Bernardo
Harris 56 Lamont Hollinquest 59 Wayne Simmons 62 Marco Rivera 63 Adam Timmerman 64 Bruce Wilkerson 65 Lindsay Knapp 67 Jeff Dellenbach 68 Gary Brown 71 Santana
Dotson 72 Earl Dotson 73 Aaron Taylor 75 Ken Ruettgers 77 John Michels 80 Derrick Mayes 81 Desmond Howard ( MVP ) 82 Don Beebe 83 Jeff Thomason 84 Andre Rison
85 Terry Mickens 86 Antonio Freeman 87 Robert Brooks 88 Keith Jackson 89 Mark
</item 1>

<item 2>
Doug Pederson
1966 ) John Huarte ( 1968 ) George Mira ( 1969 ) Rick Arrington ( 1970 -- 1971 ) Pete Liske ( 1971 -- 1972 ) John Reaves ( 1972 ) Roman Gabriel ( 1973 -- 1976 )
Mike Boryla ( 1974 -- 1976 ) Ron Jaworski ( 1977 -- 1986 ) Joe Pisarcik ( 1984 ) Randall Cunningham ( 1985 -- 1995 ) Matt Cavanaugh ( 1986 ) Scott Tinsley (
1987 ) Guido Merkens ( 1987 ) Jim McMahon ( 1991 -- 1992 ) Jeff Kemp ( 1991 ) Brad Goebel ( 1991 ) Bubby Brister ( 1993 -- 1994 ) Ken O'Brien ( 1993 ) Rodney
Peete ( 1995 -- 1998 ) Ty Detmer ( 1996 -- 1997 ) Bobby Hoying ( 1997 -- 1998 ) Koy Detmer ( 1998 -- 1999 , 2002 ,
</item 2>

<item 3>
Doug Pederson
-- 2008 ) Head coach Philadelphia Eagles ( 2009 -- 2010 ) Offensive quality control coordinator Philadelphia Eagles ( 2011 -- 2012 ) Quarterbacks coach Kansas
City Chiefs ( 2013 -- 2015 ) Offensive coordinator Philadelphia Eagles ( 2016 -- present ) Head coach Career highlights and awards As player Super Bowl champion
( XXXI ) As coach Super Bowl champion ( LII ) Career NFL statistics Pass attempts : 522 Pass completions : 286 Percentage : 54.7 TD -- INT : 12 -- 19 Passing
yards : 2,762 Passer rating : 62.3 Player stats at NFL.com Head coaching record Regular season : 20 -- 12 (. 625 ) Postseason : 3 -- 0 ( 1.000 ) Career : 23 --
12 (. 657 ) Coaching stats at PFR Douglas Irving Pederson ( born January 31 , 1968 ) is an American football coach who is currently the head coach of the
Philadelphia Eagles of the National Football League ( NFL ) . He served as the offensive coordinator of the Kansas City Chiefs from 2013 -- 2015 .
</item 3>

<item 4>
Doug Pederson
Pederson re-signed with the Dolphins again in June 1995 . After competing with Dan McGwire throughout training camp , Pederson was waived on August 22 , 1995 .
Marino suffered a knee injury during a week 6 game , so Pederson was re-signed on October 10 to serve as the third quarterback behind Kosar and McGwire for the
next two games . He was released again after Marino returned for week 9 on October 24 . First stint with Packers ( edit ) Pederson worked out for the Green Bay
Packers following week 10 in 1995 , due to a season - ending injury suffered by backup Ty Detmer and a minor injury sustained by starter Brett Favre . Third -
string quarterback T.J. Rubley was forced to play in week 10 and threw a game - ending interception after calling an audible , going against head coach Mike
Holmgren 's playcall . The Packers signed Bob Gagliano to serve as the third - stringer quarterback for weeks 11 and 12 . Pederson replaced Gagliano as the
third - string quarterback when he signed with the Packers on November 22 , 1995 .
</item 4>

<item 5>
Doug Pederson
3 Philadelphia Eagles 1.2. 4 Cleveland Browns 1.2. 5 Green Bay Packers ( second stint ) 2 Coaching career 2.1 High school 2.2 NFL assistant coaching positions
2.3 NFL head coach 2.4 Head coaching record 2.5 Coaching tree 3 Personal life 4 References 5 External links Playing career ( edit ) Early years ( edit )
Pederson was born in Bellingham , Washington , in 1968 . He attended Ferndale High School in nearby Ferndale , Washington , and was an All - State selection in
football , basketball , and baseball . After high school he graduated from Northeast Louisiana University , where he was quarterback from 1987 through 1990 . He
still holds multiple passing records at the school . Professional ( edit ) Miami Dolphins ( edit ) Pederson originally signed as a rookie free agent by the
Miami Dolphins on May 1 , 1991 , out of Northeast Louisiana University ( now University of Louisiana at Monroe ) in Monroe , Louisiana . He was waived on August
17 , 1991 , before the start of the regular season .
</item 5>

<item 6>
Doug Pederson
Bills ) Adam Gase ( Miami Dolphins ) Bill Belichick ( New England Patriots ) Todd Bowles ( New York Jets ) John Harbaugh ( Baltimore Ravens ) Marvin Lewis (
Cincinnati Bengals ) Hue Jackson ( Cleveland Browns ) Mike Tomlin ( Pittsburgh Steelers ) Bill O'Brien ( Houston Texans ) Frank Reich ( Indianapolis Colts )
Doug Marrone ( Jacksonville Jaguars ) Mike Vrabel ( Tennessee Titans ) Vance Joseph ( Denver Broncos ) Andy Reid ( Kansas City Chiefs ) Anthony Lynn ( Los
Angeles Chargers ) Jon Gruden ( Oakland Raiders ) National Football Conference NFC East NFC North NFC South NFC West Jason Garrett ( Dallas Cowboys ) Pat
Shurmur ( New York Giants ) Doug Pederson ( Philadelphia Eagles ) Jay Gruden ( Washington Redskins ) Matt Nagy ( Chicago Bears ) Matt Patricia ( Detroit Lions )
Mike McCarthy ( Green Bay Packers ) Mike Zimmer ( Minnesota Vikings ) Dan Quinn ( Atlanta Falcons ) Ron Rivera ( Carolina Panthers ) Sean Payton ( New Orleans
Saints ) Dirk Koetter ( Tampa Bay Buccaneers ) Steve Wilks ( Arizona Cardinals ) Sean McVay ( Los Angeles Rams ) Kyle Shanahan ( San Francisco 49ers ) Pete
Carroll ( Seattle Seahawks ) Links to related articles Louisiana -- Monroe Warhawks starting quarterbacks Lloyd Ray ( 1951 ) Mark
</item 6>

<item 7>
Doug Pederson
Doug Pederson - wikipedia Doug Pederson Jump to : navigation , search Not to be confused with Doug Peterson . Doug Pederson Pederson in 2016 Philadelphia Eagles
Position : Head coach Born : ( 1968 - 01 - 31 ) January 31 , 1968 ( age 50 ) Bellingham , Washington Height : 6 ft 3 in ( 1.91 m ) Weight : 221 lb ( 100 kg )
Career information High school : Ferndale ( WA ) College : Northeast Louisiana Undrafted : 1991 Career history As player : Miami Dolphins ( 1991 ) * New York /
New Jersey Knights ( 1992 ) Miami Dolphins ( 1992 -- 1994 ) Carolina Panthers ( 1995 ) * Rhein Fire ( 1995 ) Miami Dolphins ( 1995 ) Green Bay Packers ( 1995 --
1998 ) Philadelphia Eagles ( 1999 ) Cleveland Browns ( 2000 ) Green Bay Packers ( 2001 -- 2004 ) * Offseason and / or practice squad member only As coach :
Calvary Baptist Academy ( 2005 -- 2008 ) Head coach Philadelphia Eagles ( 2009 -- 2010 ) Offensive quality
</item 7>

<item 8>
Doug Pederson
1965 ) Frank Ryan ( 1962 -- 1968 ) Gary Lane ( 1967 ) Bill Nelsen ( 1968 -- 1972 ) Mike Phipps ( 1970 -- 1976 ) Don Gault ( 1970 ) Brian Sipe ( 1974 -- 1983 )
Will Cureton ( 1975 ) Dave Mays ( 1977 ) Terry Luck ( 1977 ) Paul McDonald ( 1982 -- 1984 ) Gary Danielson ( 1985 -- 1988 ) Bernie Kosar ( 1985 -- 1993 ) Jeff
Christensen ( 1987 ) Mike Pagel ( 1988 , 1990 ) Don Strock ( 1988 ) Mike Tomczak ( 1992 ) Todd Philcox ( 1992 -- 1993 ) Vinny Testaverde ( 1993 -- 1995 ) Mark
Rypien ( 1994 ) Eric Zeier ( 1995 ) Ty Detmer ( 1999 ) Tim Couch ( 1999 -- 2003 ) Doug Pederson ( 2000 ) Spergon Wynn ( 2000 ) Kelly Holcomb ( 2002 --
</item 8>

<item 9>
Penn State Nittany Lions football
2013 , 2016 Current NFL players ( edit ) As of April 29 , 2017 : Player Team Position Adrian Amos Chicago Bears Cornerback Tarow Barney New York Jets Defensive
tackle Deion Barnes Linebacker Brad Bars Defensive end NaVorro Bowman Oakland Raiders Linebacker Glenn Carson Linebacker Kyle Carter Minnesota Vikings Tight end
Jack Crawford Atlanta Falcons Defensive end Sam Ficken Los Angeles Rams Placekicker Garry Gilliam Seattle Seahawks Offensive tackle Chris Godwin Tampa Bay
Buccaneers Wide receiver Robbie Gould San Francisco 49ers Placekicker Christian Hackenberg New York Jets Quarterback Tamba Hali Kansas City Chiefs Linebacker
Chris Hogan New England Patriots Wide receiver Jordan Hill Detroit Lions Defensive tackle Mike Hull Miami Dolphins Linebacker Gerald Hodges New Orleans Saints
Linebacker Jesse James Pittsburgh Steelers Tight end Austin Johnson Tennessee Titans Defensive tackle DaQuan Jones Tennessee Titans Defensive end Sean Lee
Dallas Cowboys Linebacker Jordan Lucas Miami Dolphins Safety Michael Mauti New Orleans Saints Linebacker Matt McGloin Quarterback Derek Moye Wide receiver Carl
Nassib Cleveland Browns Defensive end Jared Odrick Defensive end Rich Ohrnberger Guard Paul Posluszny Jacksonville Jaguars Linebacker Andrew Quarless Tight end
Allen Robinson Jacksonville Jaguars Wide receiver Travis Ross Kansas City Chiefs Tight end Evan Royster Running back A.
</item 9>

<item 10>
Doug Pederson
Stan Humphries ( 1986 -- 1987 ) Doug Pederson ( 1987 -- 1990 ) Wendal Lowrey ( 1991 -- 1992 ) Robert Cobb ( 1993 ) Raymond Philyaw ( 1993 -- 1996 ) Daniel
Jeremiah ( 1997 ) Andre Vige ( 1998 ) Andy Chance ( 1999 -- 2001 ) Steven Jyles ( 2002 -- 2005 ) Kinsmon Lancaster ( 2006 -- 2008 ) Trey Revell ( 2007 -- 2009 )
Cody Wells ( 2009 , 2012 ) Kolton Browning ( 2010 -- 2013 ) Brayle Brown ( 2013 ) Pete Thomas ( 2014 ) Garrett Smith ( 2015 -- 2017 ) Earnest Carrington ( 2015
) Will Collins ( 2016 ) Caleb Evans ( 2016 -- 2017 ) 1987 Northeast Louisiana Indians football -- NCAA Division I - AA national champions Teddy Garcia Jackie
Harris Stan Humphries Doug Pederson Head coach : Pat Collins Assistant coaches : Rickey Bustle Chris Scelfo Green Bay Packers Super Bowl XXXI champions 4 Brett
Favre
</item 10>

<item 11>
Doug Pederson
91 Fletcher Cox 93 Timmy Jernigan 94 Beau Allen 95 Mychal Kendricks 96 Derek Barnett 97 Destiny Vaeao 98 Elijah Qualls Randall Goforth Aziz Shittu Dom Williams
Head coach : Doug Pederson Coaches : Eugene Chung Phillip Daniels John DeFilippo Dave Fipp Ken Flajole Keith Gray Mike Groh Matthew Harper Tim Hauck Josh Hingst
Shaun Huls Trent Miles Ryan Paganetti T.J. Paganetti Justin Peelle Spencer Phillips Frank Reich Jim Schwartz Duce Staley Jeff Stoutland Press Taylor Cory Undlin
Dino Vasso Chris Wilson Philadelphia Eagles starting quarterbacks Red Kirkman ( 1933 -- 1935 ) Jim Leonard ( 1934 , 1936 ) Stumpy Thomason ( 1935 ) Irv Kupcinet
( 1935 ) Glenn Frey ( 1936 -- 1937 ) Jess Dow ( 1938 -- 1939 ) Davey O'Brien ( 1939 -- 1940 ) Len Barnum ( 1941 ) Tommy Thompson ( 1941 -- 1942 ,
</item 11>

<item 12>
Doug Pederson
Pederson started as the third quarterback behind Couch and Spergon Wynn , until Couch suffered a season - ending injury in week 7 . Pederson started the next
six games , posting a 1 -- 5 record . In a week 13 game against the Baltimore Ravens , he was knocked out of the game with bruised ribs and replaced with Wynn .
Wynn started the next week against the Jacksonville Jaguars , but he suffered a season - ending injury and Pederson replaced him . Pederson returned for the
final two games of the season , losing both , including a 35 -- 24 loss to his former team , the Eagles , and a 24 -- 0 shutout loss to the Tennessee Titans .
Pederson was released after the season on February 22 , 2001 . Green Bay Packers ( second stint ) ( edit ) The Packers re-signed Pederson to a one - year
contract on March 13 , 2001 , to replace backup Matt Hasselbeck , who was traded to the Seattle Seahawks . Pederson was the primary backup to Favre for the
entire 2001 season , and was the primary placekick holder in every game .
</item 12>

<item 13>
Doug Pederson
Jump up ^ Smith , Timothy W. ( May 17 , 1992 ) . `` Football ; Knights Do Their Part but Ca n't Gain Playoff Berth '' . The New York Times . Retrieved 2017 - 08
- 06 . Jump up ^ `` Transactions '' . The Dispatch . June 2 , 1992 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' . The New York Times . October 8 ,
1992 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Sports Today '' . The Buffalo News . March 3 , 1993 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' .
The New York Times . August 31 , 1993 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' . The New York Times . September 1 , 1993 . Retrieved 2017 - 08
- 06 . Jump up ^ `` Doug Pederson '' . NFL.com .
</item 13>

<item 14>
Doug Pederson
The New York Times . December 9 , 2000 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Quarterback Doug Pederson officially rejoins Packers , reports Monday ; Horacek
also added '' . packers.com . March 13 , 2001 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Packers Re-Sign QB Doug Pederson '' . packers.com. April 29 , 2003 .
Retrieved 2017 - 08 - 06 . Jump up ^ `` Giants release Collins , focus search for backup on O'Donnell '' . Buffalo News . April 29 , 2004 . Retrieved 2017 - 08
- 06 . Jump up ^ `` Packers cut former No. 1 pick Tim Couch '' . ESPN.com . September 5 , 2004 . Retrieved 2017 - 08 - 06 . Jump up ^ Stapleton , Arnie (
October 4 , 2004 ) . `` Packers Suffer A Giant Loss '' . The Washington Post .
</item 14>

<item 15>
Doug Pederson
After spending the 1991 season as a free agent , the New York / New Jersey Knights of the World League of American Football ( WLAF ) drafted him in the fifth
round for the first pool of draft - eligible players on February 4 , 1992 . The second pool , which was drafted from on February 20 , consisted of players
allocated by NFL teams to the league . He was the backup quarterback to Reggie Slack with the Knights from March to May 1992 . After the WLAF season finished ,
he was re-signed by the Dolphins on June 2 , 1992 . Pederson spent 1992 training camp with the Dolphins , before being released during final roster cuts again .
He was subsequently re-signed to the team 's practice squad , where he practiced on the scout team until he was waived on October 8 , 1992 . He was re-signed by
the Dolphins after the season on March 3 , 1993 . After his third training camp with the Dolphins , he was waived again on August 31 , 1993 .
</item 15>

<item 16>
Doug Pederson
2002 , 2004 ) Doug Pederson ( 1999 ) Donovan McNabb ( 1999 -- 2009 ) A.J. Feeley ( 2002 , 2007 ) Mike McMahon ( 2005 ) Jeff Garcia ( 2006 ) Kevin Kolb ( 2009 --
2010 ) Michael Vick ( 2010 -- 2013 ) Vince Young ( 2011 ) Nick Foles ( 2012 -- 2014 , 2017 -- present ) Mark Sanchez ( 2014 -- 2015 ) Sam Bradford ( 2015 )
Carson Wentz ( 2016 -- 2017 ) Cleveland Browns starting quarterbacks Cliff Lewis ( 1946 -- 1947 , 1949 ) Otto Graham ( 1946 -- 1955 ) George Ratterman ( 1953 --
1956 ) Babe Parilli ( 1956 ) Tommy O'Connell ( 1956 -- 1957 ) Milt Plum ( 1957 -- 1961 ) Len Dawson ( 1961 ) Jim Ninowski ( 1962 -- 1963 ,
</item 16>

<item 17>
Doug Pederson
85 Terry Mickens 86 Antonio Freeman 87 Robert Brooks 88 Keith Jackson 89 Mark Chmura 90 Darius Holland 91 Shannon Clavelle 92 Reggie White 93 Gilbert Brown 94
Bob Kuberski 95 Keith McKenzie 96 Sean Jones 98 Gabe Wilkins Head coach : Mike Holmgren Coaches : Larry Brooks Nolan Cromwell Gil Haskell Johnny Holland Sherman
Lewis Jim Lind Tom Lovat Marty Mornhinweg Andy Reid Gary Reynolds Fritz Shurmur Harry Sydney Bob Valesente Philadelphia Eagles Super Bowl LII champions 4 Jake
Elliott 6 Caleb Sturgis 7 Nate Sudfeld 8 Donnie Jones 9 Nick Foles ( MVP ) 10 Mack Hollins 11 Carson Wentz 13 Nelson Agholor 14 Marcus Johnson 16 Bryce Treggs
17 Alshon Jeffery 18 Shelton Gibson 19 Rashard Davis 21 Patrick Robinson 22 Sidney Jones 23 Rodney McLeod 24 Corey Graham 26 Jaylen Watkins 27 Malcolm Jenkins
28 Wendell Smallwood 29 LeGarrette Blount 30 Corey Clement 31 Jalen Mills 32 Rasul Douglas 33 De'Vante Bausby 34 Donnel
</item 17>

<item 18>
Doug Pederson
Retrieved 2017 - 08 - 06 . Jump up ^ `` Eagles head coach Doug Pederson gives glory to God , says his faith keeps him grounded '' . Jump up ^ McLane , Jeff (
September 11 , 2016 ) . `` Pederson goes on without his first mentor -- his late father '' . The Philadelphia Inquirer . Retrieved 2017 - 08 - 06 . Jump up ^
Cuellar , Dann . `` Doug Pedersons ' neighbors ready to welcome him back home '' , WPVI - TV , January 19 , 2016 . Accessed November 29 , 2017 . `` New
Philadelphia Eagles head coach Doug Pederson and his family are excited about moving back to the area ... Before moving to Kansas City in 2011 , the Pederson
family lived on a cul - de-sac in the unit block of Hamilton Court in Moorestown , New Jersey . '' External links ( edit ) Philadelphia Eagles profile Current
head coaches of the National Football League American Football Conference AFC East AFC North AFC South AFC West Sean McDermott ( Buffalo Bills ) Adam Gase (
Miami Dolphins ) Bill Belichick ( New England Patriots ) Todd Bowles
</item 18>

<item 19>
Doug Pederson
Pederson was able to steer the Dolphins to the win . Pederson also served as the backup to recently acquired Steve DeBerg for the three games Mitchell missed
with injury . He briefly entered a week 14 game against the New York Giants while DeBerg was receiving stitches on his face . Mitchell returned as the Dolphins
' starter after week 15 , and Pederson was released in favor of backup DeBerg and third - string quarterback Hugh Millen on December 16 , 1993 . Pederson
re-signed with the Dolphins on April 16 , 1994 , after the season ended . He spent the entire 1994 season on the Dolphins ' active roster as the third - string
quarterback behind Marino and Bernie Kosar . On February 15 , 1995 , Pederson was selected by the Carolina Panthers in the twenty - second round of the NFL
Expansion Draft , after being placed on the Dolphins ' available players list on January 19 , but was released on May 24 , 1995 . He returned to the World
League after his release , playing with Rhein Fire . Pederson re-signed with the Dolphins again in June 1995 .
</item 19>

<item 20>
Doug Pederson
He spent most of his playing career as a member of the Green Bay Packers , serving as a backup quarterback to Brett Favre and holder on placekicks , and winning
Super Bowl XXXI with the team over the New England Patriots . He was also a backup to Dan Marino as a member of the Miami Dolphins , and a starting quarterback
for the Eagles and Cleveland Browns . In his second season as the Eagles ' head coach , Pederson won Super Bowl LII ( also against the Patriots ) , marking the
first Super Bowl title in franchise history . He also became just the fourth person , after Mike Ditka , Tom Flores , and Tony Dungy to win a Super Bowl as both
a player and head coach . Contents ( hide ) 1 Playing career 1.1 Early years 1.2 Professional 1.2. 1 Miami Dolphins 1.2. 2 First stint with Packers 1.2. 3
Philadelphia Eagles 1.2. 4 Cleveland Browns 1.2.
</item 20>
=== END ITEM id=c6b2d65f5dcad581 ===

=== ITEM id=6a5dccb057d2e5db ===
Gold sentences and facts:
Sentence 0: The Wire Fox Terrier is a breed of dog, one of many terrier breeds.
  Fact 0.0: The Wire Fox Terrier is a breed of dog.
  Fact 0.1: The Wire Fox Terrier is one of many terrier breeds.
Sentence 1: The West Siberian Laika or "WSL", is a breed of hunting dog and a breed of spitz type.
  Fact 1.0: The West Siberian Laika, also called WSL, is a breed of hunting dog.
  Fact 1.1: The West Siberian Laika, also called WSL, is a breed of spitz type.

Retrieved items:
<item 1>
German Spitz
German Spitz is used to refer to both a breed of dog and category or type of dog.

 Several modern breeds have been developed from the German Spitz, and are either registered as separate breeds or as varieties of German Spitz.

 All the "German Spitz type" dogs are dogs of the Spitz type of German origin.

 The Großspitz, Mittelspitz, and Kleinspitz breeds of "German Spitz type" are also called the German Spitz in English.
</item 1>

<item 2>
American Eskimo Dog
The American Eskimo Dog is a breed of companion dog originating in Germany.

 The American Eskimo is a member of the Spitz family.

 The breed's progenitors were German Spitz, but due to anti-German prejudice during the First World War, it was renamed "American Eskimo Dog".

 Although modern American Eskimos have been exported as German Spitz Gross (or Mittel, depending on the dog's height), the breeds have diverged and the
standards are significantly different.

 In addition to serving as a watchdog and companion, the American Eskimo Dog also achieved a high degree of popularity in the United States in the 1930s and
1940s as a circus performer.
</item 2>

<item 3>
Podenco Canario
Podenco Canario (In English: "Canary Islands Hound", "Canarian Warren Hound") is a breed of dog originally from the Canary Islands.

 The Podenco Canario is still used in the Canary Islands today in packs as a hunting dog, primarily used for rabbit hunting.

 The word "podenco" is Spanish for "hound".

 "Canario" means "Canarian" or "of the Canaries".
</item 3>

<item 4>
Chien Français Blanc et Noir
The Chien Français Blanc et Noir (FCI No.220) translated into English as the French White and Black Hound, is a breed of dog of the scenthound type, originating
in France.

 The breed is used for hunting in packs and descends from the old Hound of Saintonge type of large hunting dog.
</item 4>

<item 5>
Caesar (dog)
Caesar (1898–1914) was a Wire Fox Terrier owned by King Edward VII.

 He was bred in the kennels of Kathleen, Duchess of Newcastle, and became the constant companion of the King.

 After the King's death in 1910, the dog attended the funeral and walked in the procession in prominence ahead of nine kings and other heads of state.

 Caesar has been the subject of paintings, and a hand crafted hardstone model created by the House of Fabergé.
</item 5>

<item 6>
Signal Circuit of Halleston
Signal Circuit of Halleston was a Wire Fox Terrier and winner of the 1926 Westminster Kennel Club Dog Show.

 This was the 50th Westminster show, and the fourth Fox Terrier to win best in show.
</item 6>

<item 7>
Grand Anglo-Français Blanc et Orange
The Grand Anglo-Français Blanc et Orange (FCI No.324) translated into English as the Great Anglo-French White and Orange Hound, is a breed of dog used in
hunting as a scenthound, usually in packs.

 It is one of the Anglo-French hound breeds which were created by crossing French scenthounds with English (Anglo) foxhounds.
</item 7>

<item 8>
Teddy Roosevelt Terrier
The Teddy Roosevelt Terrier is a small to medium-sized American hunting terrier.

 Lower-set with shorter legs, more muscular, and heavier bone density than its cousin the American Rat Terrier.

 There is much diversity in the history of the Teddy Roosevelt Terrier breed and it shares a common early history with the American Rat Terrier, Fox Paulistinha
and Tenterfield Terrier.

 It is said the Rat Terrier background stems from the terriers or other dogs that were brought over by early English and other working class immigrants.

 Since the breed was a farm, hunting and utility dog there was little to no planned breeding other than breeding dogs with agreeable traits to each other in
order to produce the desired work ethic in the dog.

 It is assumed that the Feist (dog), Bull Terrier, Smooth Fox Terrier, Manchester Terrier, Whippet, Italian Greyhound, the now extinct English White Terrier,
Turnspit dog and or Wry Legged Terrier all share in the Teddy Roosevelt Terrier's ancestry.

 These early Ratting Terriers were then most likely bred to the Beagle or Beagle cross bred dogs (for increased scenting ability) and other dogs.
</item 8>

<item 9>
Teddy Roosevelt Terrier
Maximizing the influences from these various breeds provides the modern Teddy Roosevelt Terrier with a keen sense of awareness and prey drive, an acute sense of
smell and a very high intellect.

 Although they tend to be aloof with strangers they are devoted companion dogs with a strong desire to please and be near their owners side at all times.
</item 9>

<item 10>
West Siberian Laika
The West Siberian Laika or "WSL", is a breed of hunting dog and a breed of spitz type.

 Russian publications indicate that the term West Siberian Laika loosely applied to hunting dogs originating with the Mansi and Khanty people in Ural and West
Siberia, but there were no standards or registrations of WSL as such until 1930.

 Then WWll disrupted it for a while, but "systematic breeding with registrations" resumed after the war ended, in 1946.

 This was the time the breed began taking modern shape.

 Before that hunters only knew of Mansi Laika and Khanty Laika.

 In early 1960 many hunters in Ural still preferred the term Mansi Laika, when speaking of West Siberian Laika.

 In Russian language, the term Laika originated from the word "layat" that means to bark.

 The word Laika simply means "barker".

 Any hunting Laika is a bark pointer (pointing at animal of interest by barking and staying with the animal ).

 It is a versatile dog depending on use and environment, but in certain parts of the country they have become more specialized.
</item 10>

<item 11>
Canine degenerative myelopathy
Canine degenerative myelopathy, also known as chronic degenerative radiculomyelopathy, is an incurable, progressive disease of the canine spinal cord that is
similar in many ways to amyotrophic lateral sclerosis (ALS).

 Onset is typically after the age of 7 years and it is seen most frequently in the German shepherd dog, Pembroke Welsh corgi, and boxer dog, though the disorder
is strongly associated with a gene mutation in SOD1 that has been found in 43 breeds as of 2008, including the wire fox terrier, Chesapeake Bay retriever,
Rhodesian ridgeback, and Cardigan Welsh corgi.

 Progressive weakness and incoordination of the rear limbs are often the first signs seen in affected dogs, with progression over time to complete paralysis.

 Myelin is an insulating sheath around neurons in the spinal cord.

 One proposed cause of degenerative myelopathy is that the immune system attacks this sheath, breaking it down.

 This results in a loss of communication between nerves in lower body of the animal and the brain.
</item 11>

<item 12>
German Spitz (Klein)
The German Spitz Klein is a breed of dog of the German Spitz type.

 They are usually classed as a toy or utility breed.
</item 12>

<item 13>
Pomeranian (dog)
The Pomeranian (often known as a Pom or Pom Pom) is a breed of dog of the Spitz type that is named for the Pomerania region in Germany and Poland in Central
Europe.

 Classed as a toy dog breed because of its small size, the Pomeranian is descended from the larger Spitz type dogs, specifically the German Spitz.

 It has been determined by the Fédération Cynologique Internationale to be part of the German Spitz breed; and in many countries, they are known as the
Zwergspitz ("Dwarf-Spitz").
</item 13>

<item 14>
Grand Anglo-Français Blanc et Noir
The Grand Anglo-Français Blanc et Noir (FCI No.323) translated into English as the Great Anglo-French White and Black Hound, is a breed of dog used in hunting
as a scenthound, usually in packs.

 It is one of the Anglo-French hound breeds which were created by crossing French scenthounds with English (Anglo) Foxhounds.
</item 14>

<item 15>
Wire Fox Terrier
The Wire Fox Terrier is a breed of dog, one of many terrier breeds.

 It is a fox terrier, and although it bears a resemblance to the smooth fox terrier, they are believed to have been developed separately.
</item 15>

<item 16>
Welsh Springer Spaniel
The Welsh Springer Spaniel is a breed of dog and a member of the spaniel family.

 Thought to be comparable to the old Land Spaniel, they are similar to the English Springer Spaniel and historically have been referred to as both the Welsh
Spaniel and the Welsh Cocker Spaniel.

 They were relatively unknown until a succession of victories in dog trials by the breed increased its popularity.

 Following recognition by The Kennel Club in 1902, the breed gained the modern name of Welsh Springer Spaniel.

 The breed's coat only comes in a single colour combination of white with red markings, usually in a piebald pattern.

 Loyal and affectionate, they can become very attached to family members and are wary of strangers.

 Health conditions are limited to those common among many breeds of dog, although they are affected more than average by hip dysplasia and some eye conditions.

 They are a working dog, bred for hunting, and while not as rare as some varieties of spaniel, they are rarer than the more widely known English Springer
Spaniel with which they are sometimes confused.
</item 16>

<item 17>
Braque Francais
The Braques français are hunting dogs, from a very old type of gun dog used for pointing the location of game birds for a hunter.

 There are two breeds of Braque français, both from the south of France, the Braque français, type Gascogne (French Pointing Dog - Gascogne type, larger size)
and the Braque français, type Pyrénées (French Pointing Dog - Pyrenean type, smaller size) They are popular hunting dogs in France, but are seldom seen
elsewhere.
</item 17>

<item 18>
English Springer Spaniel
The English Springer Spaniel is a breed of gun dog in the Spaniel family traditionally used for flushing and retrieving game.

 It is an affectionate, excitable breed with a typical lifespan of twelve to fourteen years.

 They are very similar to the Welsh Springer Spaniel and are descended from the Norfolk or Shropshire Spaniels of the mid-19th century; the breed has diverged
into separate show and working lines.

 The breed suffers from average health complaints.

 The show-bred version of the breed has been linked to "rage syndrome", although the disorder is very rare.

 It is closely related to the Welsh Springer Spaniel and very closely to the English Cocker Spaniel; less than a century ago, springers and cockers would come
from the same litter.

 The smaller "cockers" hunted woodcock while the larger littermates were used to flush, or "spring," game.

 In 1902, The Kennel Club recognized the English Springer Spaniel as a distinct breed.

 They are used as sniffer dogs on a widespread basis.

 The term "Springer" comes from the historic hunting role, where the dog would flush (spring) birds into the air.
</item 18>

<item 19>
Old Jock
Old Jock (1859–1871), was a Fox Terrier famous during the late 19th and early 20th centuries.

 A mostly white dog, he ran briefly with a hunting kennel before becoming a show dog, most notably with a victory at the show which popularised the Fox Terrier.

 His main show rivalry was with a dog named Tartar, and along with a dog named Trap, the three were popular sires of the Fox Terrier breed.

 He was also involved in the early formation of the Jack Russell Terrier and the Dandie Dinmont Terrier breeds.
</item 19>

<item 20>
Fox Terrier
Fox Terriers are two different breeds of the terrier dog type: the Smooth Fox Terrier and the Wire Fox Terrier.

 Both of these breeds originated in the 19th century from a handful of dogs who are descended from earlier varieties of British terriers, and are related to
other modern white terrier breeds.

 In addition, a number of breeds have diverged from these two main types of fox terrier and have been recognised separately, including the Jack Russell Terrier,
Miniature Fox Terrier and Rat Terrier.

 The Wire and Smooth Fox Terriers share similar characteristics, the main differences being in the coat and markings.

 They have been successful in conformation shows, more prominently in America than their homeland.
</item 20>
=== END ITEM id=6a5dccb057d2e5db ===

=== ITEM id=458a8ccde1419c51 ===
Gold sentences and facts:
Sentence 0: `` Rip It Up '' was a 1983 single by Scottish post-punk band Orange Juice . It was the second single to be released from their 1982 album of the same name . The song became the band 's only UK top 40 success , reaching no . 8 in the chart . `` Rip It Up '' signalled a departure from the sound of the band 's earlier singles , with Chic - influenced guitars and using a synthesiser to create a more disco - oriented sound .
  Fact 0.0: 'Rip It Up' was a 1983 single by Scottish post-punk band Orange Juice.
  Fact 0.1: 'Rip It Up' was the second single released from Orange Juice's 1982 album of the same name.
  Fact 0.2: 'Rip It Up' became Orange Juice's only UK top 40 success.
  Fact 0.3: 'Rip It Up' reached no. 8 in the chart.
  Fact 0.4: 'Rip It Up' signalled a departure from the sound of the band's earlier singles.
  Fact 0.5: 'Rip It Up' had Chic-influenced guitars.
  Fact 0.6: 'Rip It Up' used a synthesiser to create a more disco-oriented sound.
Sentence 1: `` Rip It Up '' Single by Orange Juice from the album Rip It Up B - side `` Snake Charmer '' `` A Sad Lament '' Released February 1983 Format 7 '' 12 '' Recorded Berwick Street Studios , London Genre Post-punk Label Polydor Songwriter ( s ) Edwyn Collins Producer ( s ) Martin Hayles Orange Juice singles chronology `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 ) `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 )
  Fact 1.0: 'Rip It Up' is a single by Orange Juice from the album Rip It Up.
  Fact 1.1: The B-side of 'Rip It Up' is 'Snake Charmer'.
  Fact 1.2: The B-side of 'Rip It Up' is 'A Sad Lament'.
  Fact 1.3: 'Rip It Up' was released in February 1983.
  Fact 1.4: 'Rip It Up' was released in 7-inch and 12-inch formats.
  Fact 1.5: 'Rip It Up' was recorded at Berwick Street Studios, London.
  Fact 1.6: 'Rip It Up' is in the post-punk genre.
  Fact 1.7: 'Rip It Up' was released on the Polydor label.
  Fact 1.8: 'Rip It Up' was songwritten by Edwyn Collins.
  Fact 1.9: 'Rip It Up' was produced by Martin Hayles.
  Fact 1.10: Orange Juice's singles chronology lists 'I Ca n't Help Myself' (1982), 'Rip It Up' (1983) and 'Flesh of My Flesh' (1983).

Retrieved items:
<item 1>
Rip It Up (Orange Juice song)
Discogs . Retrieved 26 May 2013 . ^ Jump up to : `` Orange Juice - Rip It Up ( Song ) '' . charts.org.nz . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice -
Rip It Up '' . Discogs . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice '' . Official Charts Company . Retrieved 26 May 2013 .
</item 1>

<item 2>
Rip It Up (Orange Juice song)
It marked a departure from their previous guitar - pop based material , instead utilising Chic style guitar - funk and a bubbling Roland TB - 303 synthesiser
bassline , becoming the first chart single to feature the instrument . The song also features a snatch of the guitar riff from `` Boredom '' , a song by
Buzzcocks that featured on their debut Spiral Scratch EP . The riff chimes briefly in , just as Collins namechecks the song in the lyrics claiming that `` ...
and my favourite song is entitled ' Boredom ' . '' Backing vocals on the song were provided by Paul Quinn , the lead singer of fellow Scottish band Bourgie
Bourgie , with whom Collins would later record a single in 1984 , a cover of the Velvet Underground song `` Pale Blue Eyes . '' Music video ( edit ) The video
opens with the band in a futuristic , but cheaply constructed , control room as they sing , dance and operate various controls . The band then watch themselves
on a monitor screen as they walk down a rainy British high street dressed in incongruous , brightly coloured summer clothes .
</item 2>

<item 3>
Rip It Up (Orange Juice song)
Track listing ( edit ) Single 7 '' No . Title Writer ( s ) Length 1 . `` Rip It Up '' Edwyn Collins 3 : 51 2 . `` Snake Charmer '' Malcolm Ross 4 : 43 Double 7
'' No . Title Writer ( s ) Length 1 . `` Rip It Up '' Edwyn Collins 2 . `` Snake Charmer '' Malcolm Ross 3 . `` Love Sick '' ( Live ) Edwyn Collins 4 . `` A Sad
Lament '' Edwyn Collins 12 '' No . Title Writer ( s ) Length 1 . `` Rip It Up '' ( Long Version ) Edwyn Collins 2 .
</item 3>

<item 4>
Total Eclipse of the Heart
54 . French would recall : `` I just thought oh well that was great ... I 've ( worked with ) Mike Stock and Matt Aitken and it was a dream come true ... we
tried and I had a great time ... And then about two months later I had a call out of the blue from Mike saying the buzz will not die down on this track so we
're going to re-record the beginning ... and we 're going to re-release it at the beginning of 1995 . '' According to French , her remake of `` Total Eclipse of
the Heart '' became popular in the UK and the US in distinct remixes : `` the slower version was the one that actually took a hold in the UK where originally
they started with the fast one and then decided to go with the ( remix which began ) in the same vein as the Bonnie Tyler version ( and then ) sped up when the
chorus came in ... In the US it was the ( remix ) which was fast all the way through . '' Weekly charts ( edit ) Chart ( 1994 ) Peak position UK Singles (
Official Charts Company ) 54 Chart ( 1995 ) Peak position Australia ( ARIA ) Belgium ( Ultratop 50
</item 4>

<item 5>
Total Eclipse of the Heart
Video performances have also been released on Tyler 's DVDs , Bonnie on Tour ( 2006 ) and the DVD edition of Live in Germany 1993 . Credits and personnel ( edit
) Credits adapted from AllMusic ( from the album , Faster Than the Speed of Night ) : Bonnie Tyler -- lead vocals Rick Derringer -- guitar Steve Buslowe -- bass
guitar Roy Bittan -- piano Larry Fast -- synthesizers Steve Margoshes -- additional synths Max Weinberg -- drums Jimmy Maelen -- percussion Holly Sherwood --
lead backing vocals Rory Dodd -- `` Turn around '' and backing vocals Eric Troyer -- backing vocals Other versions by Bonnie Tyler ( edit ) Since the original
release in 1983 , Tyler has re-recorded the song several times for albums and subsequent single releases . Her first and most successful re-recording of the
song was released in 2003 . Tyler recorded a French / English duet version called `` Si demain ... ( Turn Around ) '' with Kareen Antonn . It peaked at number
one in France and Belgium . Tyler released another version of the song in 2004 as a duet with Peter Brocklehurst on his album For You .
</item 5>

<item 6>
Rip It Up (Orange Juice song)
The video then cuts back to the control room , this time with the band playing their instruments superimposed over it , before returning to more scenes of a
British city in torrential rain as the band walk around in scuba diving gear . The video finally cuts back to the band playing in a silver foil covered room ,
before superimposing them over a pile of random photographs . UK single release ( edit ) `` Rip It Up '' was released as a single in the UK in February 1983 .
The seven inch vinyl version of the single was available in three versions , a double pack including a second seven - inch and a fold out poster , along with
two versions of the standard release , initially with a silver injection moulded labels , and then subsequently with paper printed labels . The song was also
released on twelve inch vinyl , with extended versions of the title track and B - side . All versions were housed in a paper sleeve depicting a US P - 40
Warhawk fighter plane ( decorated with eyes and teeth ) partially submerged , tail first , in the sea , drawn by Edwyn Collins . Track listing ( edit ) Single 7
'' No .
</item 6>

<item 7>
Rip It Up (Orange Juice song)
8 in the chart . `` Rip It Up '' signalled a departure from the sound of the band 's earlier singles , with Chic - influenced guitars and using a synthesiser to
create a more disco - oriented sound . The song was sampled in 2009 by British soul singer Beverley Knight on her song `` In Your Shoes '' from the album 100 %
. In 2014 , NME ranked it at number 216 in its list of The 500 Greatest Songs of All Time . It was also included by Pitchfork at number 157 in a list of The
Best 200 Songs of the 1980s . Contents ( hide ) 1 Recording and influences 2 Music video 3 UK single release 3.1 Track listing 4 Chart positions 5 References 6
External links Recording and influences ( edit ) Roland TB - 303 The song was recorded as part of the sessions for Orange Juice 's second studio album and would
go on to become the title track of said album .
</item 7>

<item 8>
Rip It Up (Orange Juice song)
Rip It Up ( Orange Juice song ) - wikipedia Rip It Up ( Orange Juice song ) Jump to : navigation , search `` Rip It Up '' Single by Orange Juice from the album
Rip It Up B - side `` Snake Charmer '' `` A Sad Lament '' Released February 1983 Format 7 '' 12 '' Recorded Berwick Street Studios , London Genre Post-punk
Label Polydor Songwriter ( s ) Edwyn Collins Producer ( s ) Martin Hayles Orange Juice singles chronology `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' (
1983 ) `` Flesh of My Flesh '' ( 1983 ) `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 ) `` Rip It Up '' was a 1983
single by Scottish post-punk band Orange Juice . It was the second single to be released from their 1982 album of the same name . The song became the band 's
only UK top 40 success , reaching no . 8 in the chart .
</item 8>

<item 9>
Rip It Up (Orange Juice song)
Official Charts Company . Retrieved 26 May 2013 . External links ( edit ) Music video on YouTube ( hide ) Orange Juice Edwyn Collins James Kirk David McClymont
Steven Daly Malcolm Ross Zeke Manyika Studio albums You Ca n't Hide Your Love Forever Rip It Up Texas Fever The Orange Juice Singles `` Falling and Laughing ''
`` Rip It Up '' Compilations Ostrich Churchyard The Heather 's on Fire The Glasgow School Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Rip_It_Up_(Orange_Juice_song)&oldid=751734896 '' Categories : 1983 singles Orange Juice ( band ) songs 1983 songs
Polydor Records singles Songs written by Edwyn Collins Hidden categories : Use dmy dates from May 2015 Use British English from May 2015 All articles with
unsourced statements Articles with unsourced statements from August 2013 Track listings with deprecated parameters Talk Contents About Wikipedia Add links This
page was last edited on 27 November 2016 , at 15 : 08 . About Wikipedia
</item 9>

<item 10>
Rip It Up (Orange Juice song)
`` Rip It Up '' ( Long Version ) Edwyn Collins 2 . `` A Sad Lament '' ( Long Version ) Edwyn Collins Chart positions ( edit ) Chart ( 1983 ) Peak position UK
Singles Chart 8 New Zealand Singles Chart 42 References ( edit ) Jump up ^ http://www.rocklistmusic.co.uk/nme_500_greatest_songs_2014.htm Jump up ^
http://pitchfork.com/features/lists-and-guides/9700-the-200-best-songs-of-the-1980s/?page=3 ^ Jump up to : `` Buzzcocks : Boredom / Orange Juice : Rip It Up ''
. Stylus Magazine . 25 August 2004 . Retrieved 26 May 2013 . ^ Jump up to : `` Orange Juice - Rip It Up 12 '' . Discogs . Retrieved 26 May 2013 . Jump up ^ ``
Orange Juice - Rip It Up '' . Discogs . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice - Rip It Up '' . Discogs . Retrieved 26 May 2013 .
</item 10>
=== END ITEM id=458a8ccde1419c51 ===

=== ITEM id=1ecbbd24f7c69e11 ===
Gold sentences and facts:
Sentence 0: A. planci has a very wide Indo - Pacific distribution . It is perhaps most common in Australia , but can occur at tropical and subtropical latitudes from the Red Sea and the east African coast across the Indian Ocean , and across the Pacific Ocean to the west coast of Central America . It occurs where coral reefs or hard coral communities occur in this region .
  Fact 0.0: A. planci has a very wide Indo-Pacific distribution.
  Fact 0.1: A. planci is perhaps most common in Australia.
  Fact 0.2: A. planci can occur at tropical and subtropical latitudes from the Red Sea.
  Fact 0.3: A. planci can occur at tropical and subtropical latitudes from the east African coast.
  Fact 0.4: A. planci can occur across the Indian Ocean.
  Fact 0.5: A. planci can occur across the Pacific Ocean to the west coast of Central America.
  Fact 0.6: A. planci occurs where coral reefs or hard coral communities occur in this region.

Retrieved items:
<item 1>
The crown-of-thorns starfish lives wherever coral reefs or hard-coral communities occur. Adults are typically 25–35 cm across and may have up to 21 flexible
arms, losing the fivefold symmetry seen early in life. Rows of tube feet help them grip and bend around corals. Their long, sharp spines form a crown-like
shape; coloration ranges from subdued browns and greys to bright warning colors.
</item 1>

<item 2>
The crown-of-thorns starfish (Acanthaster planci) is a large Indo-Pacific starfish that feeds mainly on hard-coral polyps. Its upper surface bears venomous,
thorn-like spines. It inhabits coral reefs from the Red Sea and East Africa across the Indian and Pacific oceans, including Australia. Its taxonomy has a long,
confusing history, with many former names. Eastern Pacific specimens have distinctive plump bodies and short, blunt spines. Genetic studies found
</item 2>

<item 3>
Crown-of-thorns starfish have sharp aboral and blunt oral spines, but their body surface is soft and membranous. Out of water, it can rupture, leaking fluid and
causing the body and spines to collapse; living starfish recover their shape when reimmersed. The family Acanthasteridae contains only one genus, and its
taxonomic placement is debated. Based on morphological similarities to Oreasteridae, Blake moved it from Spinulosida to Val
</item 3>

<item 4>
Crown-of-thorns starfish
Its prehensile ability arises from the two rows of numerous tube feet that extend to the tip of each arm . In being multiple - armed , it has lost the five-fold
symmetry ( pentamerism ) typical of starfish , although it begins its life cycle with this symmetry . Adult crown - of - thorns starfish normally range in size
from 25 to 35 cm ( 9.8 to 13.8 in ) . They have up to 21 arms . Although the body of the crown of thorns has a stiff appearance , it is able to bend and twist
to fit around the contours of the corals on which it feeds . The underside of each arm has a series of closely fitting plates which form a groove and extend in
rows to the mouth . They are usually of subdued colours , pale brown to grey - green , but they may be garish with bright warning colours in some parts of their
wide range . The long , sharp spines on the sides of the starfish 's arms and upper ( aboral ) surface resemble thorns and create a crown - like shape , giving
the creature its name .
</item 4>

<item 5>
Crown-of-thorns starfish
A. planci has a very wide Indo - Pacific distribution . It is perhaps most common in Australia , but can occur at tropical and subtropical latitudes from the
Red Sea and the east African coast across the Indian Ocean , and across the Pacific Ocean to the west coast of Central America . It occurs where coral reefs or
hard coral communities occur in this region .
</item 5>

<item 6>
Crown-of-thorns starfish
In the classic pattern for echinoderms , the bilaterally symmetrical larva is replaced by a pentamerously symmetrical stage at metamorphosis , with the latter
's body axis bearing no relationship to that of the larva . Thus the newly metamorphosed starfish are five - armed and are 0.4 -- 1 mm diameter . ( Note the
size of the tube feet relative to the size of the animal . ) They feed on the thin coating layers of hard encrusting algae ( coralline algae ) on the undersides
of dead coral rubble and other concealed surfaces . They extend their stomach over the surface of the encrusting algae and digest the tissue , as in the feeding
by larger crown - of - thorns starfish on hard corals . The living tissue of the encrusting algae is approximately pink to dark red and feeding by these early
juveniles results in white scars on the surface of the algae ( photograph ) . During the next months , the juveniles grow and add arms and associated
madreporites in the pattern described by Yamaguchi until the adult numbers is attained 5 -- 7 months after metamorphosis .
</item 6>

<item 7>
Crown-of-thorns starfish
The starfish show preferences between the hard corals on which they feed . They tend to feed on branching corals and table - like corals , such as Acropora
species , rather than on more rounded corals with less exposed surface area , such as Porites species . Avoidance of Porites and some other corals may also be
due to resident bivalve molluscs and polychaete worms in the surface of the coral which discourage the starfish . Similarly , some symbionts , such as small
crabs , living within the complex structures of branching corals , may ward off the starfish as it seeks to spread its stomach over the coral surface . In reef
areas of low densities of hard coral , reflecting the nature of the reef community or due to feeding by high density crown - of - thorns , the starfish may be
found feeding on soft corals ( Alcyonacea ) . The starfish are cryptic in behavior during their first two years , emerging at night to feed . They usually
remain so as adults when solitary . The only evidence of a hidden individual may be white feeding scars on adjacent coral .
</item 7>

<item 8>
Crown-of-thorns starfish
The juveniles were found in a variety of habitats where they were highly concealed : under coral blocks and rubble in the boulder zone of the exposed reef front
; on dead bases of Acropora species in more sheltered areas ; in narrow spaces within the reef crest ; and on the fore - reef slope to depths of 8 m . Growth
rates on Suva Reef were found to be 2.6 , 16.7 and 5.3 mm / month increase in diameter in the pre-coral feeding , early coral feeding and adult phases ,
respectively . This is in accord with the sigmoidal pattern of size versus age observed in laboratory studies , i.e. slow initial growth , a phase of very rapid
growth beginning at coral feeding and tapering off of growth after the starfish reaches sexual maturity . In reefs in the Philippines , female and male
specimens matured at 13 and 16 cm respectively . Stump identified bands in the upper surface spines of A. planci and attributed these to annual growth bands .
</item 8>

<item 9>
Crown-of-thorns starfish
However , historic records of distribution patterns and numbers are hard to come by , as SCUBA technology , necessary to conduct population censuses , had only
been developed in the previous few decades . To prevent overpopulation of crown - of - thorns causing widespread destruction to coral reef habitats , humans
have implemented a variety of control measures . Manual removals have been successful , but are relatively labour - intensive . Injecting sodium bisulphate into
the starfish is the most efficient measure in practice . Sodium bisulphate is deadly to crown - of - thorns , but it does not harm the surrounding reef and
oceanic ecosystems . To control areas of high infestations , teams of divers have had kill rates of up to 120 per hour per diver . The practice of dismembering
them was shown to have a kill rate of 12 per hour per diver and the diver performing this test was spiked three times . Therefore , it is for this reason and
not rumours that they might be able to regenerate that dismembering is not recommended . An even more labour - intensive route , but less risky to the diver ,
is to bury them under rocks or debris .
</item 9>

<item 10>
Crown-of-thorns starfish
00775630.167. 1 . Jump up ^ Kenchington , R ( 1978 ) . `` The crown - of - thorns crisis in Australia : A retrospective analysis '' . Environmental
Conservation. 5 ( 1 ) : 11 -- 20 . doi : 10.1017 / s0376892900005191 . Jump up ^ James , Peter ( 1976 ) . Requiem for the Reef . Brisbane : Foundation Press .
ISBN 0 - 9597383 - 0 - 4 . Jump up ^ Brown , and Willey ( 1972 ) . Crown of Thorns : The Death of the Great Barrier Reef ? . Angus and Robertson . ISBN 0 - 207
- 12390 - X . Jump up ^ Reichelt , RE ; Bradbury , RH ; Moran , P J. ( 1990 ) . `` The crown - of - thorns starfish , Acanthaster planci , on the Great Barrier
Reef '' . Mathematical and Computer Modelling.
</item 10>

<item 11>
Hidden crown-of-thorns starfish may be detected by white feeding scars on nearby coral. In early to midsummer, they aggregate high on reefs and synchronously
release gametes, likely prompted by a spawning pheromone, improving fertilisation. At high densities, they move day and night while competing for living coral.
Their sharp upper-surface spines provide mechanical defense, alongside chemical defenses; the Triton’s trumpet is a major predator.
</item 11>

<item 12>
Crown-of-thorns starfish
It occurs where coral reefs or hard coral communities occur in this region . Contents ( hide ) 1 Description 2 Taxonomy 2.1 Family 2.2 Genus and species 2.3
Genetic studies 3 Biology 3.1 Toxins 3.2 Behaviour 3.3 Predators 4 Life - cycle 4.1 Gametes and embryos 4.2 Larval stages 4.3 Metamorphosis , development and
growth 4.4 Field observations of life - cycle 5 Ecology 5.1 Ecological impact on reefs 5.2 Population outbreaks 5.3 Causes of population outbreaks 6 Population
control 7 References 8 External links Description ( edit ) Unusual brightly coloured crown - of - thorns starfish , Thailand The body form of the crown - of -
thorns starfish is fundamentally the same as that of a typical starfish , with a central disk and radiating arms . Its special traits , however , include being
disc - shaped , multiple - armed , flexible , prehensile , and heavily spined , and having a large ratio of stomach surface to body mass .
</item 12>

<item 13>
Crown-of-thorns starfish
ISBN 978 - 0 - 412 - 03541 - 8 . Jump up ^ Caso , M.J. ( 1974 ) . `` External morphology of Acanthaster planci ( Linnaeus ) '' . Journal of the Marine
Biological Associataion of India . 16 ( 1 ) : 83 -- 93 . Jump up ^ `` Crown of Thorns Starfish ( Acanthaster Planci ) . '' Crown of Thorns Starfish Videos ,
Photos and Facts . Web . 5 November 2014 . < http://www.arkive.org/crown-of-thorns-starfish/acanthaster-planci/ > . Jump up ^ Shedd , John G. ( 2006 ) . ``
Crown of Thorns Sea Star '' . Shedd Aquarium . Archived from the original on 2014 - 02 - 22 . Retrieved 2013 - 06 - 29 . ^ Jump up to : Lucas , J.S. ; Jones ,
M.M. ( 1976 ) .
</item 13>

<item 14>
Crown-of-thorns starfish
The spines are stiff and very sharp , and readily pierce through soft surfaces . Despite the battery of sharp spines on the aboral surface and blunt spines on
the oral surface , the crown - of - thorns starfish 's general body surface is membranous and soft . When the starfish is removed from the water , the body
surface ruptures and the body fluid leaks out , so the body collapses and flattens . The spines bend over and flatten , as well . They recover their shape when
reimmersed , if they are still alive . Taxonomy ( edit ) Family ( edit ) The family Acanthasteridae is monogeneric ; its position within the Asteroides is
unsettled . It is generally recognised as a distinctly isolated taxon . Recently , Blake concluded from comparative morphology studies of Acanthaster planci
that it has strong similarities with various members of the Oreasteridae . He transferred Acanthasteridae from the Spinulosida to the Valvatida and assigned it
a position near to the Oreasteridae , from which it appears to be derived .
</item 14>

<item 15>
Crown-of-thorns starfish have brittle spines that can break off in tissue and require surgical removal. Saponins occur throughout their lifecycle: egg saponins
resemble those in adults and likely persist in larvae; predator mouthing and rejection suggest juveniles also contain them. Adults prey on coral polyps, using
tube feet to cling closely to coral, then extending their stomach over the surface and secreting enzymes that liquefy coral tissue for nutrient absorption.
</item 15>

<item 16>
Crown-of-thorns starfish
This leaves a white scar of coral skeleton which is rapidly infested with filamentous algae . An individual starfish can consume up to 6 square metres ( 65 sq
ft ) of living coral reef per year . In a study of feeding rates on two coral reefs in the central Great Barrier Reef region , large starfish ( 40 cm and
greater diameter ) killed about 61 cm2 / day in winter and 357 -- 478 cm2 / day in summer . Smaller starfish , 20 -- 39 cm , killed 155 and 234 cm2 / day in the
equivalent seasons . The area killed by the large starfish is equivalent to about 10 m ( 110 sq ft ) from these observations . Differences in feeding and
locomotion rates between summer and winter reflect the fact that the crown - of - thorns , like all marine invertebrates , is a poikilotherm whose body
temperature and metabolic rate are directly affected by the temperature of the surrounding water . In tropical coral reefs , crown - of - thorns specimens reach
mean locomotion rates of 35 cm / min , which explains how outbreaks can damage large reef areas in relatively short periods .
</item 16>

<item 17>
Crown-of-thorns starfish
The spines , which are brittle , may also break off and become embedded in the tissue where they must be removed surgically . Saponins seem to occur throughout
the lifecycle of the crown - of - thorns starfish . The saponins in the eggs are similar to those in the adult tissues , and presumably these carry over to the
larvae . The mouthing behaviour of predators of juvenile starfish with rejection suggests the juveniles contain saponins . Behaviour ( edit ) Juveniles
concealed under coral rubble Feeding scars of white coral skeleton Feeding on branching Acropora coral Starfish ' competing ' for remaining live coral The adult
crown - of - thorns is a carnivorous predator that usually preys on reef coral polyps . It climbs onto a section of living coral colony using the large number
of tube feet on its oral surface and flexible body . It fits closely to the surface of the coral , even the complex surfaces of branching corals . It then
extrudes its stomach out through its mouth over the surface to virtually its own diameter . The stomach surface secretes digestive enzymes that allow the
starfish to absorb nutrients from the liquefied coral tissue .
</item 17>

<item 18>
Crown-of-thorns starfish
This article 's use of external links may not follow Wikipedia 's policies or guidelines . Please improve this article by removing excessive or inappropriate
external links , and converting useful links where appropriate into footnote references . ( March 2016 ) ( Learn how and when to remove this template message )
An overview of the crown - of - thorns starfish as observed on the Great Barrier Reef Current status of crown - of - thorns starfish on Australia 's Great
Barrier Reef History of outbreaks of crown - of - thorns starfish on Australia 's Great Barrier Reef since 1986 ( Animation ) Recent information on crown - of -
thorns starfish on Australia 's Great Barrier Reef Controlling crown - of - thorns starfish Crown - of - thorn outbreak simulation Microdocs : Crown - of -
thorns Acanthaster planci expedition 1969 to Eastern Caroline Islands An infographic relating to the crown - of - thorns starfish in the Great Barrier Reef
Crown of Thorns starfish 1971 Fathom magazine ( Australia ) Taxon identifiers Wd : Q26634 ADW : Acanthaster_planci ARKive : acanthaster - planci BioLib :
</item 18>

<item 19>
Crown-of-thorns starfish
Crown - of - thorns starfish - wikipedia Crown - of - thorns starfish Jump to : navigation , search Crown - of - thorns starfish Scientific classification
Kingdom : Animalia Phylum : Echinodermata Class : Asteroidea Order : Valvatida Family : Acanthasteridae Genus : Acanthaster Species : Acanthaster planci
Binomial name Acanthaster planci ( Linnaeus , 1758 ) The crown - of - thorns starfish , Acanthaster planci , is a large , multiple - armed starfish that usually
preys upon hard , or stony , coral polyps ( Scleractinia ) . The crown - of - thorns starfish receives its name from venomous thorn - like spines that cover its
upper surface , resembling the biblical crown of thorns . It is one of the largest starfish in the world . A. planci has a very wide Indo - Pacific distribution
.
</item 19>

<item 20>
Crown-of-thorns starfish
ARKive : acanthaster - planci BioLib : 422188 EoL : 598484 Fossilworks : 100993 GBIF : 2271208 iNaturalist : 50915 ITIS : 157194 NCBI : 133434 WoRMS : 213289
NDL : 01030270 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Crown-of-thorns_starfish&oldid=814983736 '' Categories : Acanthasteridae Fauna of
Western Australia Animals described in 1758 Invasive echinoderm species Hidden categories : All articles with dead external links Articles with dead external
links from September 2010 CS1 maint : Multiple names : authors list CS1 errors : external links Articles needing more detailed references Articles with '
species ' microformats All articles with unsourced statements Articles with unsourced statements from March 2016 Wikipedia external links cleanup from March
2016 Wikipedia spam cleanup from March 2016 Talk Contents About Wikipedia Wikispecies Afrikaans Azərbaycanca Български Cebuano Čeština Deutsch Español Français
한국어
</item 20>
=== END ITEM id=1ecbbd24f7c69e11 ===
