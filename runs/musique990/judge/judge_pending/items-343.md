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

This file has 2 items.

=== ITEM id=31ce0c524b6f1b20 ===
Gold sentences and facts:
Sentence 0: The location of the Super Bowl is chosen by the NFL well in advance, usually three to five years before the game. Cities place bids to host a Super Bowl and are evaluated in terms of stadium renovation and their ability to host. In 2014, a document listing the specific requirements of Super Bowl hosts was leaked, giving a clear list of what was required for a Super Bowl host. Much of the cost of the Super Bowl is to be assumed by the host community, although some costs are enumerated within the requirements to be assumed by the NFL. Some of the host requirements include:
  Fact 0.0: The location of the Super Bowl is chosen by the NFL well in advance.
  Fact 0.1: The Super Bowl location is usually chosen three to five years before the game.
  Fact 0.2: Cities place bids to host a Super Bowl.
  Fact 0.3: Cities bidding to host a Super Bowl are evaluated in terms of stadium renovation and their ability to host.
  Fact 0.4: In 2014, a document listing the specific requirements of Super Bowl hosts was leaked.
  Fact 0.5: The leaked 2014 document gave a clear list of what was required for a Super Bowl host.
  Fact 0.6: Much of the cost of the Super Bowl is to be assumed by the host community.
  Fact 0.7: Some Super Bowl costs are enumerated within the requirements to be assumed by the NFL.
  Fact 0.8: The text lists some of the Super Bowl host requirements.
Sentence 1: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 1.0: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987.
  Fact 1.1: Sega Enterprises followed suit with the Mega Drive in 1988.
  Fact 1.2: The PC Engine and the Mega Drive were launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively.
  Fact 1.3: Both the PC Engine and the Mega Drive were built on 16-bit architectures.
  Fact 1.4: Both the PC Engine and the Mega Drive offered improved graphics and sound over the 8-bit NES.
  Fact 1.5: It took several years for Sega's system to become successful.
  Fact 1.6: Nintendo executives were in no rush to design a new system.
  Fact 1.7: Nintendo executives reconsidered when they began to see their dominance in the market slipping.
Sentence 2: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 2.0: The Nintendo Entertainment System (NES) is an 8-bit home video game console that was developed and manufactured by Nintendo.
  Fact 2.1: The NES was initially released in Japan as the Family Computer (also known as Famicom, abbreviated FC) on July 15, 1983.
  Fact 2.2: The NES was released in North America during 1985.
  Fact 2.3: The NES was released in Europe during 1986.
  Fact 2.4: The NES was released in Australia in 1987.
  Fact 2.5: In South Korea, the NES was known as the Hyundai Comboy and was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 2.6: The NES was succeeded by the Super Nintendo Entertainment System.
Sentence 3: NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
  Fact 3.0: NFL is a 1989 football video game.
  Fact 3.1: NFL was developed by Atlus.
  Fact 3.2: NFL was published by LJN exclusively for the Nintendo Entertainment System.

Retrieved items:
<item 1>
Super Bowl curse
The home field curse affects the host team of the Super Bowl. So far no team has yet managed to reach the Super Bowl in their home stadium. Four teams with
Super Bowls in their home venue have qualified for the divisional playoffs: the 1994 Miami Dolphins, the 1998 Miami Dolphins, the 2016 Houston Texans, and the
2017 Minnesota Vikings, the Vikings being the first to qualify for their conference's title game. From 1966 -- 2011 (excluding the six Super Bowl games held in
a stadium without a professional team), the Super Bowl host team has had 11 winning seasons, four split seasons, and 25 losing seasons. Mathematically, the
probability of that many losing seasons or more occurring by chance (assuming a 50 percent chance of having a losing season (disregarding. 500 seasons)) is 7.69
percent. It should be noted, however, that the Super Bowl host stadium is selected several years before the game is played, without regard to the teams that
qualify.
</item 1>

<item 2>
Super Bowl
The location of the Super Bowl is chosen by the NFL well in advance, usually three to five years before the game. Cities place bids to host a Super Bowl and are
evaluated in terms of stadium renovation and their ability to host. In 2014, a document listing the specific requirements of Super Bowl hosts was leaked, giving
a clear list of what was required for a Super Bowl host. Much of the cost of the Super Bowl is to be assumed by the host community, although some costs are
enumerated within the requirements to be assumed by the NFL. Some of the host requirements include:
</item 2>

<item 3>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 3>

<item 4>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 4>

<item 5>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 5>

<item 6>
Super Bowl
The NFL owners meet to make a selection on the site, usually three to five years prior to the event. In 2007, NFL commissioner Roger Goodell suggested that a
Super Bowl might be played in London, perhaps at Wembley Stadium. The game has never been played in a region that lacks an NFL franchise; seven Super Bowls have
been played in Los Angeles, but none were held there in the 21 - year period when the league had no team in the area. New Orleans, the site of the 2013 Super
Bowl, invested more than $1 billion in infrastructure improvements in the years leading up to the game.
</item 6>

<item 7>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 7>

<item 8>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 8>

<item 9>
Super Bowl XLVIII
Super Bowl XLVIII was an American football game between the American Football Conference (AFC) champion Denver Broncos and National Football Conference (NFC)
champion Seattle Seahawks to decide the National Football League (NFL) champion for the 2013 season. The Seahawks defeated the Broncos 43 -- 8, the largest
margin of victory for an underdog and tied for the third largest point differential overall (35) in Super Bowl history with Super Bowl XXVII (1993). It was the
first time the winning team scored over 40 points, while holding their opponent to under 10. This became the first Super Bowl victory for the Seahawks and the
fifth Super Bowl loss for the Broncos, the most of any team. The game was played on February 2, 2014, at MetLife Stadium at the Meadowlands Sports Complex in
East Rutherford, New Jersey, the first Super Bowl played outdoors in a cold - weather city and the first Super Bowl to be played on February 2.
</item 9>

<item 10>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 10>
=== END ITEM id=31ce0c524b6f1b20 ===

=== ITEM id=6983434afe3aaa4b ===
Gold sentences and facts:
Sentence 0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 0.0: Sno*Drift is a rally racing event held annually in Montmorency County, Michigan.
  Fact 0.1: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 0.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 0.3: Sno*Drift is currently organized into three distinct rallies.
  Fact 0.4: One of the three Sno*Drift rallies is the national championship event covering both days of rallying.
  Fact 0.5: Two of the three Sno*Drift rallies are regional rally events, each covering one of the two days.
  Fact 0.6: Competitors may be entered in any or all of the Sno*Drift events simultaneously.
Sentence 1: In November 2014, development was underway, and Armie Hammer joined the cast. By April 2015, Aja Naomi King and Gabrielle Union joined the cast. In subsequent months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined. Filming took place in Georgia in May 2015 and lasted 27 days. Parker used the a cappella choir from Wiley College on the soundtrack. Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great Debaters.
  Fact 1.0: In November 2014, development of the film was underway, and Armie Hammer joined the cast.
  Fact 1.1: By April 2015, Aja Naomi King and Gabrielle Union joined the cast.
  Fact 1.2: In subsequent months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined the cast.
  Fact 1.3: Filming took place in Georgia in May 2015 and lasted 27 days.
  Fact 1.4: Parker used the a cappella choir from Wiley College on the soundtrack.
  Fact 1.5: Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great Debaters.
Sentence 2: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 2.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 2.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 2.2: The largest municipality by land area in Georgia is Augusta, a consolidated city-county.
  Fact 2.3: Augusta spans 302.47 sq mi (783.4 km).
  Fact 2.4: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 2.5: Edge Hill and Santa Claus each cover 0.18 sq mi (0.47 km).
Sentence 3: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 3.0: Alpena Power Company is a public utility company.
  Fact 3.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 3.2: Alpena Power Company also provides electricity to southeastern Presque Isle County.
  Fact 3.3: Alpena Power Company also provides electricity to the village of Hillman, in Montmorency County.
  Fact 3.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 3.5: Alpena Power Company was founded in 1881 by George N. Fletcher.

Retrieved items:
<item 1>
The Birth of a Nation (2016 film)
In November 2014, development was underway, and Armie Hammer joined the cast. By April 2015, Aja Naomi King and Gabrielle Union joined the cast. In subsequent
months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined. Filming took place in Georgia in May 2015 and lasted 27 days. Parker used
the a cappella choir from Wiley College on the soundtrack. Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great
Debaters.
</item 1>

<item 2>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 2>

<item 3>
Where the Heart Is (2000 film)
After... 17 - year - old and seven months pregnant Novalee Nation (Natalie Portman) is abandoned by boyfriend Willy Jack Pickens (Dylan Bruno) at the local
Walmart in Sequoyah when she uses the restroom and buys new shoes, she meets Thelma ``Sister ''Husband (Stockard Channing) who presents her with a buckeye tree,
and Moses Whitecotton (Keith David), a local photographer who advises her to give her baby a strong name. A sickly and homeless Novalee is forced to live in the
Walmart, undetected. Novalee is also acquainted with surly librarian Forney Hull (James Frain) who looks after his alcoholic sister Mary Elizabeth (Margaret
Hoard). During a thunderstorm Novalee, alone at Walmart, goes into labor. Forney, who is now in awe of Novalee, smashes through the Walmart window to help
deliver her child whom she names Americus. Novalee instantly becomes a media darling, and in hospital is befriended by Nurse Lexie Coop (Ashley Judd).
</item 3>

<item 4>
Gone with the Wind (film)
Gone with the Wind Theatrical pre-release poster Directed by Victor Fleming Produced by David O. Selznick Screenplay by Sidney Howard Based on Gone with the
Wind by Margaret Mitchell Starring Clark Gable Vivien Leigh Leslie Howard Olivia de Havilland Music by Max Steiner Cinematography Ernest Haller Edited by Hal C.
Kern James E. Newcom Production companies Selznick International Pictures Metro - Goldwyn - Mayer Distributed by Loew's Inc. Release date December 15, 1939
(1939 - 12 - 15) (Atlanta premiere) Running time 221 minutes 234 -- 238 minutes (with overture, intermission, entr'acte, and exit music) Country United States
Language English Budget $3.85 million Box office > $390 million
</item 4>

<item 5>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner, from her romantic pursuit of Ashley
Wilkes, who is married to his cousin, Melanie Hamilton, to her marriage to Rhett Butler. The leading roles are portrayed by Vivien Leigh (Scarlett), Clark Gable
(Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 5>

<item 6>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 6>

<item 7>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film, adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and the
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner. It follows her romantic pursuit of
Ashley Wilkes, who is married to his cousin, Melanie Hamilton, and her subsequent marriage to Rhett Butler. The leading roles are played by Vivien Leigh
(Scarlett), Clark Gable (Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 7>

<item 8>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 8>

<item 9>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 9>

<item 10>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 10>
=== END ITEM id=6983434afe3aaa4b ===
