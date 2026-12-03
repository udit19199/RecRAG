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

=== ITEM id=fcb41c47a25e2e84 ===
Gold sentences and facts:
Sentence 0: Hank Moonjean died from pancreatic cancer at his Hollywood Hills residence on October 7, 2012, at the age of 82. He was survived by his partner of 53 years, Bradley Bennett.
  Fact 0.0: Hank Moonjean died from pancreatic cancer.
  Fact 0.1: Hank Moonjean died at his Hollywood Hills residence on October 7, 2012.
  Fact 0.2: Hank Moonjean was 82 years old when he died.
  Fact 0.3: Hank Moonjean was survived by his partner of 53 years, Bradley Bennett.
Sentence 1: The Rehabilitation Center at Hollywood Hills was a private nursing home located in Hollywood, Florida, United States with 152 beds. It was owned by Jack Michel and affiliated with Larkin Community Hospital. It was acquired by Hollywood Property Investments in 2015.
  Fact 1.0: The Rehabilitation Center at Hollywood Hills was a private nursing home.
  Fact 1.1: The Rehabilitation Center at Hollywood Hills was located in Hollywood, Florida, United States.
  Fact 1.2: The Rehabilitation Center at Hollywood Hills had 152 beds.
  Fact 1.3: The Rehabilitation Center at Hollywood Hills was owned by Jack Michel.
  Fact 1.4: The Rehabilitation Center at Hollywood Hills was affiliated with Larkin Community Hospital.
  Fact 1.5: The Rehabilitation Center at Hollywood Hills was acquired by Hollywood Property Investments in 2015.

Retrieved items:
<item 1>
Sean Hampton
Born in Ocala, Florida, Hampton is the youngest of five children of a dentist father and a professional model mother. After graduating high school, Hampton
enrolled at Stetson University to pursue a career in law. While in school he not only joined Sigma Nu fraternity (Delta Mu chapter), but caught onto acting.
After college he married his current wife Jennifer and the two moved to Los Angeles where they currently reside.
</item 1>

<item 2>
Daejeon Hanbat Baseball Stadium
The Daejeon Hanbat Baseball Stadium, also known as the Hanwha Life Insurance Eagles Park due to sponsorship reasons, is a baseball park in Daejeon, South Korea.
The stadium is located in southern skirt of Daejeon, vicinity of Daejeon Station. Located in Daejeon Hanbat Sports Complex with other main sports facilities in
Daejeon, it is currently used as home of Hanwha Eagles of Korea Professional Baseball League.
</item 2>

<item 3>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 3>

<item 4>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 4>

<item 5>
Dana MacDuff
He and his older brother, Brandon R. MacDuff (born 1954), a 1972 graduate of Blair High School, have formed Oakdale Pictures, a production company in Reno.
</item 5>

<item 6>
Pam Beesly
When David Wallace makes an offer to buy the company Michael negotiates in order to get their jobs at Dunder Mifflin back instead, including adding Pam to the
sales team. In ``Company Picnic '', Pam, after dominating the company volleyball tournament, injures her ankle during a game and is taken to the hospital
against her wishes. At the hospital, the camera crew is stationed outside an exam room while a doctor updates Jim and Pam on her condition. There is no audio as
the camera shows Jim and Pam embrace, looking shocked and ecstatic. It is implied that she is pregnant and is confirmed in the Season 6 premiere,`` Gossip''.
</item 6>

<item 7>
Winter Saloon
The Winter Saloon, also known as Harm's Bar, is a historic structure in Norwood Young America, Minnesota, United States. The building was placed on the National
Register of Historic Places (NRHP) on January 4, 1980.
</item 7>

<item 8>
Meditations in an Emergency
In the season's first episode, ``For Those Who Think Young, ''the book is read by an unknown character in a bar and later by the show's main character, Don
Draper. At the conclusion of the episode, a passage from the fourth section of the poem`` Mayakovsky'' is read as Draper inscribes the book to a then - unknown
recipient with the message, ``Made me think of you - D '', and subsequently places the book in an envelope and drops it in the mailbox. In the season's 12th
episode,`` The Mountain King'', Draper, visiting California on business, visits Anna Draper and finds the book he sent on her bookshelf -- revealing that she
was the previously unknown recipient. Episode 13, ``Meditations in an Emergency '', is set at the time of the Cuban Missile Crisis and takes its title directly
from O'Hara's book.
</item 8>

<item 9>
Pretty in Pink
Molly Ringwald as Andie Walsh Harry Dean Stanton as Jack Walsh Jon Cryer as Philip F. ``Duckie ''Dale Annie Potts as Iona James Spader as Steff McKee Andrew
McCarthy as Blane McDonough Kate Vernon as Benny Hanson Andrew Dice Clay as Bouncer Kristy Swanson as Duckette Alexa Kenin as Jena Hoeman Dweezil Zappa as Simon
Gina Gershon as Trombley
</item 9>

<item 10>
The Thundermans
The series revolves around the Thundermans, a family with superpowers who try to live normal lives in the fictional town of Hiddenville. Phoebe dreams of being
a superhero and using her powers for good, while her twin brother Max wants to be the next big supervillain and use his powers for evil. Parents Hank and Barb
attempt to live normal lives and not use their superpowers - albeit not very successfully - while Nora and Billy enjoy using theirs whenever possible. A former
supervillain named Dr. Colosso has been transmogrified into a rabbit and lives in Max's lair in the basement, offering him advice on becoming a villain.
</item 10>

<item 11>
Riverside Plaza
Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson that opened in Minneapolis, Minnesota in 1973. Situated on the edge of
downtown Minneapolis in the Cedar-Riverside neighborhood, and next to both the University of Minnesota's West Bank and Augsburg University, the site contains
the 39-story McKnight Building, the tallest structure outside of the city's central business district. Initially known as Cedar Square West, exterior shots of
the complex were featured on television as the residence of Mary Richards in sixth and seventh seasons of "The Mary Tyler Moore Show".
</item 11>

<item 12>
The Wolverine (film)
Meanwhile, Yukio arrives and kills Dr. Green. As Logan fights the Silver Samurai. The Silver Samurai severs Logan's adamantium claws and begins to extract
Logan's healing abilities through his bone marrow, revealing himself to be Ichirō, who had faked his death. Ichirō regains his youth, but Mariko intervenes and
stabs Ichirō with Logan's severed claws. Logan regenerates his bone claws and kills Ichirō. Logan collapses and has one final hallucination of Jean, in which he
decides to finally let her go. Mariko becomes CEO of Yashida Industries and bids farewell to Logan as he prepares to leave Japan. Yukio vows to stay by Logan's
side as his bodyguard, and they depart to places unknown.
</item 12>

<item 13>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 13>

<item 14>
Hank Schrader
Hank visits Saul's bodyguard Huell (Lavell Crawford) and manipulates him into believing that Walt has put a hit on him. Huell confesses that he and his partner
Kuby (Bill Burr) helped move Walt's money from a storage unit with a rental van, but that he does not know where Walt hid it. Hank then checks with the rental
company to learn that the van no longer has GPS. Hoping to learn the money's whereabouts, Hank and Jesse devise a plan to trick Walt. Jesse calls Walt claiming
that he has found the money and threatens to burn it if he does n't meet with him. Hank and Jesse follow Walt to the money's location via the cell phone signal.
Upon seeing that nobody is there, Walt realizes that Jesse has tricked him and calls his associate Jack Welker (Michael Bowen), telling him to bring his gang of
neo-Nazis to kill Jesse. He calls off the hit when he sees Hank and Gomez are accompanying Jesse. Walt gives himself up and lets Hank arrest him. When Jack's
crew arrive, a gunfight erupts in which Gomez is killed and Hank is wounded.
</item 14>

<item 15>
Warren Hill (murderer)
Warren Hill (June 1960 – January 27, 2015) was a prisoner executed in Georgia in the United States. Hill was originally sentenced to life imprisonment for
shooting and killing his girlfriend, Myra Wright, in 1985. He was subsequently sentenced to death for killing his cellmate, Joseph Handspike. In 1990 Hill
killed Handspike in their cell by bludgeoning him to death with a wooden board studded with nails.
</item 15>

<item 16>
James Hemming
James Hemming died in Kingston Hospital, Kingston upon Thames, leaving an estate worth £1,615,879 net. Beneficiaries from his will included Oxfam, National
Children's Bureau, Amnesty International UK, Friends of the Earth, World Wide Fund for Nature, Greenpeace, Cancer Research Campaign, British Humanist
Association, Arthritis and Rheumatism Council, Unicef, and the Adlerian Society for Individual Psychology.
</item 16>

<item 17>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 17>

<item 18>
Kauffmann Memorial
Kauffmann Memorial is a public artwork by American artist William Ordway Partridge, located at Rock Creek Cemetery in Washington, D.C., United States. Kauffmann
Memorial was originally surveyed as part of the Smithsonian's Save Outdoor Sculpture! survey in 1993. The memorial is a tribute and grave for the former owner
of the "Washington Star", Samuel Kauffmann.
</item 18>

<item 19>
Hank Voight
In ``Start Digging '', Hank is offered a meritorious promotion to Lieutenant by Commander Emma Crowley (Barbara Eve Harris) and the CPD brass as part of the new
Chicago Police Superintendent's reorganization of the department that includes getting officers like him off the streets. However, before Hank could either
accept or decline the promotion, his son Justin was assaulted and later died of his injuries, causing Hank to go on a revenge mission using whatever means
necessary to find Justin's murderer. He takes the murderer to the silos, he makes him dig a hole and then kills him.
</item 19>

<item 20>
Hank Schrader
Walt begs Jack to spare Hank, offering him $80 million in exchange for his brother - in - law's life. Hank refuses to beg for his life, however, and asks how
such an intelligent man as Walt could be too naive to see that Jack had already made his decision. Hank then tells Jack to do what he has to do, at which point
Jack shoots him in the head, killing him.
</item 20>

<item 21>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 21>

<item 22>
Heirs to the Dare
Heirs to the Dare is a reality television show which premiered on March 10, 2014 on The Discovery Channel. The show followed three stunt performers in the
footsteps of daredevils past, primarily Evel Knievel, to perform dangerous stunts today. The three stunt performers are Henry “The Pitbull” Rife, Bubba
Blackwell, and Super Joe Reed. Discovery describes the show as "Bubba, Henry, and Super Joe soar through the air on bikes and ATVs for the thrill of it. They
break bones, but they also break records."
</item 22>

<item 23>
Mike Dow
Mike Dow was born in South Carolina and was raised as a foster child. He had a troubled childhood. His father left his family when he was ten and his mother
suffered from mental illness. As a consequence Mike became a ward of the state. Later at about the age of fourteen, he was taken in by his maternal grandfather,
Henry Gainous.
</item 23>

<item 24>
Fred Gwynne
Fred Gwynne's performance as Jud Crandall in Pet Sematary was based on author Stephen King himself, who is only an inch shorter than the actor, and uses a
similarly thick Maine dialect. Gwynne also had roles in the movies Simon, On the Waterfront, So Fine, Disorganized Crime, The Cotton Club, Captains Courageous,
The Secret of My Success, Water, Ironweed, Fatal Attraction and The Boy Who Could Fly. Despite his misgiving about having been typecast, he also agreed to
reprise the role of Herman Munster for the 1981 TV reunion movie The Munsters' Revenge. Gwynne played Judge Chamberlain Haller in his last film, the 1992 comedy
My Cousin Vinny. As a Yale Law School - educated judge in the film, he used a Southern accent in his verbal sparring with Joe Pesci's character, Vincent ``Vinny
''Gambini.
</item 24>

<item 25>
Mother-in-Law Lounge
The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It
is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful
murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
</item 25>

<item 26>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 26>

<item 27>
Hank Moonjean
Hank Moonjean died from pancreatic cancer at his Hollywood Hills residence on October 7, 2012, at the age of 82. He was survived by his partner of 53 years,
Bradley Bennett.
</item 27>

<item 28>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 28>

<item 29>
Pension Mimosas
1924. Louise Noblet keeps a small hotel, the Pension Mimosas, on the Côte d'Azur in the south of France, with her husband Gaston who is also a supervisor in
local casino. Many of their clientele are luckless gamblers hoping for success in the local casino. Childless themselves, Louise and Gaston have been bringing
up the young Pierre while his father serves a prison sentence, but they are dismayed when the father is released early and comes to take back his son.
</item 29>

<item 30>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 30>

<item 31>
Full Moon in Blue Water
Full Moon in Blue Water is a 1988 film directed by Peter Masterson. It stars Gene Hackman and Teri Garr.
</item 31>

<item 32>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 32>

<item 33>
Where the Heart Is (2000 film)
Her estranged mother Mama Lil (Sally Field), visits after seeing her daughter on television, and disappears with the money donated by well - wishers. Sister
Husband arrives and offers to take in Novalee and Americus. Three years later, Novalee becomes a photographer with the help of Moses. When a tornado blows
through Sequoyah, Sister Husband is killed. In her memory, Novalee shoots a picture of Americus and the still - standing buckeye tree amidst the damage from the
storm. After the funeral, Novalee finds out that she is the beneficiary of Sister's estate, totaling around $40,000. Novalee builds a new home for herself and
Americus on Sister's land.
</item 33>

<item 34>
Heinz in the Moon
Heinz in the Moon (German: Heinz im Mond) is a 1934 German comedy film directed by Robert A. Stemmle and starring Heinz Rühmann, Rudolf Platte and Annemarie
Sörensen. Stemmle renamed the title from Hans to Heinz to take advantage of the star's popularity.
</item 34>

<item 35>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 35>

<item 36>
List of My Name Is Earl characters
Carlton Hickey (played by Beau Bridges) is Earl and Randy's father. He first appears in ``Cost Dad the Election ''where he had run for mayor but lost because of
Earl's shenanigans that got the latter arrested. He originally ran for mayor because of the airport flight path was directed over his residential area, causing
his entire house to vibrate several times a day, which angers him very much. He is sorely disappointed in his sons and refused to have anything to do with Earl.
However, he gradually realizes his son's efforts to improve his life were sincere and he and Earl are able to mend their relationship. In the episode`` Dad's
Car'', he says that he had originally planned to name Earl after himself, but had put in an extra loop on the ``C ''when using cursive writing on the birth
certificate.
</item 36>

<item 37>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 37>

<item 38>
Randy and Sharon Marsh
Randy Marsh and Sharon Marsh (née Kimble) are fictional characters in the animated television series "South Park". They are the most prominent set of parents on
the show and a middle-class married couple who raise their 10-year-old son Stan and 13-year-old daughter Shelly in the fictional town of South Park, Colorado.
Their first names are derived from the first names of series co-creator Trey Parker's parents, and Parker describes Randy as "the biggest dingbat in the entire
show". According to the season 16 episode "Reverse Cowgirl", the Marsh home address is 260 Avenidas de los Mexicanos.
</item 38>

<item 39>
The Dukes of Hazzard
Government to refrain from distilling moonshine in exchange for Bo and Luke's freedom. As a result, Bo and Luke are on probation and not allowed to carry
firearms -- instead, they often use compound bows, sometimes with arrows tipped with dynamite -- or to leave Hazzard County unless they get probation permission
from their probation officer, Boss Hogg, although the exact details of their probation terms vary from episode to episode. Sometimes it is implied that they
would be jailed for merely crossing the county line; on other occasions, it is shown that they may leave Hazzard, as long as they are back within a certain time
limit. Several other technicalities of their probation also came into play at various times.
</item 39>

<item 40>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 40>

<item 41>
Dana MacDuff
He was born in Pasadena, California, to the actor Tyler MacDuff and the former Beverlie May Anderson (born 1930), who divorced in 1961. He is named for his
father's close friend, the actor Dana Andrews. He graduated in 1974 from Blair International Baccalaureate School in Pasadena. Like his father, Dana MacDuff
served in the United States Navy, having been on active duty from 1974–1977. He then worked as a page at the American Broadcasting Company. After working in
features for a time, he accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland. He returned to Hollywood in 1995 to produce
films.
</item 41>

<item 42>
Jim Halpert
In ``The Merger '', Jim's and Pam's reunion is awkward. Pam is overjoyed, but Jim is clearly uncomfortable. He lets Pam know that he is seeing someone, and
gradually Karen is introduced as his girlfriend. As Jim settles back in at Scranton, he uses his promotion as an excuse to avoid his old interactions and pranks
with Pam, claiming that pulling pranks is not appropriate for his position. However, in time, Jim does return to his old ways, especially targeting Andy
Bernard, a Stamford transfer, and Dwight.
</item 42>

<item 43>
San Andreas (film)
On October 14, 2013, Dwayne Johnson closed a deal to star in the film, playing the role of a helicopter pilot searching for his daughter after an earthquake. On
February 4, 2014, Alexandra Daddario joined the cast. On March 12, 2014, Carla Gugino joined the cast, reuniting with Dwayne Johnson, with whom she starred in
Race to Witch Mountain and Faster. On March 14, 2014, Game of Thrones actor Art Parkinson joined the film's cast. On April 1, 2014, Archie Panjabi joined the
earthquake film. On April 5, 2014, Todd Williams also joined the film, to play Marcus Crowlings, an old Army friend of Johnson's character. On April 15, 2014,
Colton Haynes was added to the cast of the film. On April 29, Ioan Gruffudd joined the cast of the film. Gruffudd played Daniel Reddick, a wealthy real estate
developer who is dating Johnson's character's estranged wife. On May 28, Will Yun Lee joined the cast to play Dr.
</item 43>

<item 44>
Better Call Saul (season 4)
The first and second seasons mainly took place in 2002, with season three advancing the storyline to 2003. The fourth season also takes place mainly in 2003,
with the last three episodes taking place in 2004. In season four, Jimmy (Bob Odenkirk) and Kim (Rhea Seehorn) struggle to cope with Chuck's (Michael McKean)
death. Howard Hamlin (Patrick Fabian) believes that his decision to force Chuck out of HHM led to Chuck's death, and suffers with depression and disengagement
from work. Mike (Jonathan Banks) performs security inspections at Madrigal, disregarding the fact that his consulting contract was supposed to be only a paper
transaction. Gus (Giancarlo Esposito) has his suspicions about Nacho (Michael Mando) after Hector's (Mark Margolis) stroke. Nacho becomes a mole for Gus inside
the Salamanca organization. Gus hires an engineer and construction crew to begin construction of the meth ``superlab ''under the industrial laundry. Lalo
Salamanca (Tony Dalton) arrives to begin running the family's drug business.
</item 44>

<item 45>
Say Hello 2 Heaven
Cornell wrote ``Say Hello 2 Heaven ''as a tribute to his roommate, Mother Love Bone vocalist Andrew Wood, who at the time had recently died of a heroin
overdose.
</item 45>

<item 46>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 46>

<item 47>
J. Stuart Wells House
J. Stuart Wells House, now the Ernest H. Parsons Funeral Home, is a historic home located at Binghamton in Broome County, New York, USA. It was built in
1867-1870 and designed by the noted New York State architect Isaac G. Perry. It is a -story brick dwelling on a cut stone foundation and topped by a hipped,
cross-gabled roof. It was expanded in the 1940s-1950s and features a wrap-around porch. Also on the property is a 2-story brick carriage house.
</item 47>

<item 48>
List of American Dad! characters
Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self. This facet of his personality is hinted at when he helps Snot
and Toshi beat up a drugged Steve and screams that they should kill Steve's whole family. Barry describes his parents as ignorant and implies that they engage
in bondage sex play and smoke pot. Other statements about his parents imply that they abuse him or are negligent, making him sleep in their basement and often
forgetting he is their son (and that they even have a son).
</item 48>

<item 49>
C. K. Schoonmaker Stone House
The C. K. Schoonmaker Stone House is located on Queens Highway near the hamlet of Kerhonkson, New York, United States, in the Ulster County town of Rochester.
It is a stone bank house erected in the early 19th century.
</item 49>

<item 50>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 50>

<item 51>
Pam Beesly
While he is asked how he`` would function here in New York'', Jim is shown to have his mind back in Scranton, still distracted by the thought of Pam. Jim
withdraws his name from consideration and drives back to the office, where he interrupts a talking head Pam is doing for the documentary crew by asking her out
for dinner. She happily accepts, visibly moved, abandoning a train of thought about how she would be fine if Jim got the job and never came back to Scranton.
Karen quits soon after, becoming the regional manager at Dunder Mifflin's Utica branch.
</item 51>

<item 52>
Komani Psychiatric Hospital
Komani Psychiatric Hospital is a government funded psychiatric hospital and drug rehabilitation centre in Queenstown, Eastern Cape in South Africa.
</item 52>

<item 53>
Hale & Kilburn
The Hale & Kilburn company of Philadelphia was a furniture manufacturing company founded by Henry S. Hale and Cheney Kilburn. The Hale & Kilburn company's
primary business was the production of railroad car seats for the greatly expanding American railroad companies. The Hale & Kilburn company was sold to J.P.
Morgan & Co. in 1911 for $9 million.
</item 53>

<item 54>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 54>

<item 55>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 55>

<item 56>
Thinking of Home
Thinking of Home is an album by jazz saxophonist Hank Mobley recorded on July 31, 1970 but not released by the Blue Note label until 1980. It features
performances by Mobley with Woody Shaw, Cedar Walton, Eddie Diehl, Mickey Bass, and Leroy Williams and was Mobley's final recordings for Blue Note, and his 26th
album on the label.
</item 56>

<item 57>
Rehabilitation Act of 1973
The Rehabilitation Act of 1973, (Pub. L. 93 -- 112, 87 Stat. 355, enacted September 26, 1973), is a federal law, codified as 29 U.S.C. § 701 et seq. The
principal sponsor of the bill was Rep. John Brademas (IN - 3). The Rehabilitation Act of 1973 replaces the Vocational Rehabilitation Act of 1973, to extend and
revise the authorization of grants to States for vocational rehabilitation services, with special emphasis on services to those with the most severe
disabilities, to expand special Federal responsibilities and research and training programs with respect to individuals with disabilities, to establish special
responsibilities in the Secretary of Health, Education, and Welfare for coordination of all programs with respect to individuals with disabilities within the
Department of Health, Education, and Welfare, and for other purposes.
</item 57>

<item 58>
The Rehabilitation Center at Hollywood Hills
The Rehabilitation Center at Hollywood Hills was a private nursing home located in Hollywood, Florida, United States with 152 beds. It was owned by Jack Michel
and affiliated with Larkin Community Hospital. It was acquired by Hollywood Property Investments in 2015.
</item 58>

<item 59>
Ute Cemetery
Ute Cemetery, known as Evergreen Cemetery in the 19th century, is located on Ute Avenue in Aspen, Colorado, United States. It is a small, overgrown parcel with
approximately 200 burials. In 2002 it was listed on the National Register of Historic Places.
</item 59>

<item 60>
The Path (TV series)
Eddie Lane lives in Upstate New York with his wife Sarah and their two children, Hawk and Summer. They are all members of the Meyerist Movement, which combines
aspects of New Age philosophy, shamanism, Scientology, Christian mysticism and Utopianism with a few elements from the Shakers, Sufism, Tibetan Buddhism and
Freemasonry ritual. Eddie returns from Peru, where he had undergone a spiritual retreat designed to advance him further up Meyerism's spiritual ladder.
Unbeknownst to his family, while in Peru, Eddie experienced a revelation which causes him to question his faith in Meyerism. Meanwhile, Cal Roberts, a friend of
Sarah's and one of Meyerism's top leaders, is looking to expand their influence and deal with the imminent death of their founder, Doctor Stephen Meyer.
</item 60>

<item 61>
Karen Page
Karen's father, Dr. Paxton Page, fakes his own kidnapping and death so that he can assume the guise of the villain Death's - Head. Karen returns to her parents'
home in Fagan Corners, Vermont to investigate her father's disappearance. Daredevil follows her. In the ensuing battle between Daredevil and Death's Head,
Death's Head spills a vat of molten cobalt over Daredevil, but realizes that Karen is endangered. This brings him back to his senses, and he pushes Daredevil
and Karen to safety. He appears to die in this act of self - sacrifice, when he is coated in the molten cobalt. After the battle with Death's Head, Daredevil
reveals his true identity to Karen. She constantly fears for Matt's safety, but he can not give up fighting crime. Karen eventually leaves him and moves to
California to pursue an acting career. She finds work as an actress in a daytime soap opera.
</item 61>

<item 62>
Medical Center of the Rockies
Medical Center of the Rockies, located in Loveland, Colorado, is the sister hospital of Poudre Valley Hospital in Fort Collins, Colorado. Both are operated by
UCHealth. The hospital is home to a regional heart center where open heart surgery is performed; a regional neurosciences center that cares for victims of head
and back injury, stroke, spinal cord and nervous system diseases, as well as several neurosurgical intensive care beds.
</item 62>

<item 63>
Boyd Kirkland
Boyd Douglas Kirkland (November 4, 1950 – January 27, 2011) was an American television director of animated cartoons. He was best known for his work on "X-Men
Evolution". His other famous works included "". He suffered from idiopathic pulmonary fibrosis (IPF) and interstitial lung disease (ILD). While in ICU at Ronald
Reagan UCLA Medical Center, he died waiting for a lung transplant on January 27, 2011. He has a book dedicated to him called Guardians of the Galaxy cosmic
team-up.
</item 63>

<item 64>
Money Monster
Flamboyant television financial expert Lee Gates is in the midst of the latest edition of his show, Money Monster. Less than 24 hours earlier, IBIS Clear
Capital's stock inexplicably cratered, apparently due to a glitch in a trading algorithm, costing investors $800 million. Lee planned to have IBIS CEO Walt
Camby appear for an interview about the crash, but Camby unexpectedly left for a business trip to Geneva.
</item 64>

<item 65>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 65>

<item 66>
Raeanne Presley
Raeanne Presley is an American politician of the Republican Party, having served four terms as Mayor of Branson, Missouri. Presley had previously served as an
alderman in Branson, and had lost an election for mayor to Lou Schaeffer in the mid-1990s. She was defeated for re-election in 2015 by the current mayor, Karen
Best.
</item 66>

<item 67>
Highway to Heaven
Highway to Heaven is an American television drama series that ran on NBC from 1984 to 1989. The series aired for five seasons, running a total of 111 episodes.
The series starred Michael Landon as Jonathan Smith, and Victor French—-Landon's co-star from "Little House on the Prairie"-—as Mark Gordon. Jonathan is an
angel who has been stripped of his wings and is now "on probation", sent to Earth. He meets Mark, a retired policeman now bouncing from job to job. At first
distrustful of Jonathan, Mark comes to realize his true nature and is then given a job: to assist Jonathan in helping troubled people on Earth. Jonathan and
Mark are given assignments by "The Boss" (i.e. God), where they are required to use their humanity to help various troubled souls overcome their problems.
</item 67>

<item 68>
Paul-Louis Halley
The inquest into the death of Paul-Louis Halley took place in Oxford, England, in late October 2005. A jury returned a verdict of accidental death.
</item 68>

<item 69>
The Orthopedic Specialty Hospital
The Orthopedic Specialty Hospital (TOSH) was founded in 1991 and is a facility located in Murray, Utah, United States, at the former Intermountain Healthcare
Cottonwood Hospital location. It includes 36 clinical patient rooms, ten surgery suites, a human performance research laboratory, a 25-meter lap pool, a full
weight and exercise room, and a rehabilitation center.
</item 69>

<item 70>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 70>

<item 71>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 71>

<item 72>
Jay M. Robbins
Jay M. Robbins (born December 2, 1945, in Pasadena, California) is an American trainer in thoroughbred horse racing based in California. He is the son of
veterinarian Dr. Jack Robbins, President and founding Director of Oak Tree Racing Association.
</item 72>

<item 73>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 73>

<item 74>
David Xavier Cifu
David Xavier Cifu (born July 17, 1962, New York City, New York) is an American physiatrist, researcher, and medical educator. He is the Associate Dean for
Innovation and System Integration in the School of Medicine at Virginia Commonwealth University School of Medicine, the chairman and Herman J. Flax M.D.
Professor of the Department of Physical Medicine and Rehabilitation (PM&R) at Virginia Commonwealth University (VCU) in Richmond, Virginia, staff physiatrist at
the Hunter Holmes McGuire Veterans Administration Medical Center (HHM-VAMC), founding director of the VCU-Center for Rehabilitation Science and Engineering and
senior TBI specialist in the Department of Veterans Affairs' Veterans Health Administration.
</item 74>

<item 75>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 75>

<item 76>
Dale Horvath
Dale Horvath is a fictional character from the comic book series The Walking Dead and is portrayed by Jeffrey DeMunn in the American television series of the
same name. The character's death in the latter half of the second season of the show marks a significant departure from the comics, where Dale survived much
longer. In both media, he is shown to be the group's primary moral center.
</item 76>

<item 77>
The Office (American TV series)
Jim and Pam marry and have a baby named Cecelia Marie Halpert. Meanwhile, Andy and Erin develop mutual interest in one another, but find their inherent
awkwardness inhibits his attempts to ask her out on a date. Rumors of bankruptcy begin to surround Dunder Mifflin, and by Christmas, Wallace announces to the
branch that Dunder Mifflin has accepted a buyout from Sabre Corporation, a printer company. While Wallace and other executives are let go, the Scranton office
survives due to its relative success within the company, and Michael Scott is now the highest level employee at Dunder Mifflin.  In the season finale, Dwight
buys the office park. Michael agrees to make an announcement to the press regarding a case of faulty printers. When Jo Bennet, Sabre CEO, asks how she can repay
him, Michael responds that she could bring Holly back to the Scranton branch.
</item 77>

<item 78>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 78>

<item 79>
Psychiatric Rehabilitation Journal
Psychiatric Rehabilitation Journal is a peer-reviewed medical journal published by the American Psychological Association. It was established in 1978 and covers
research on the topics of "rehabilitation, psychosocial treatment, and recovery of people with serious mental illnesses". The current editor-in-chief is Sandra
G. Resnick (Yale University).
</item 79>

<item 80>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 80>

<item 81>
William A. Gahl
William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
</item 81>

<item 82>
Casey's Shadow
Casey's Shadow is a 1978 drama Metrocolor film directed by Martin Ritt and starring Walter Matthau. The film was based on a short story in "Ruidoso" (published
April 29,1974, in The New Yorker magazine) by John McPhee. Much of the exterior shots were done in the town of Opelousas, LA (20 miles north of Lafayette, LA).
</item 82>

<item 83>
San Andreas (film)
On May 28, Will Yun Lee joined the cast to play Dr. Kim Park, the co-director of the Caltech Seismology Lab in the film. On June 11, Australian singer and
actress Kylie Minogue joined the film to play Gruffudd's sister.
</item 83>

<item 84>
Jason Morgan (General Hospital)
Jason Morgan is a fictional character on the ABC soap opera, General Hospital. Created by Thom Racina and Leah Laiman, he is most notably played by Daytime Emmy
Award - winning actor Steve Burton, who joined the cast in 1991 and vacated the role in 2012. Jason was born offscreen in September 1981 and the character made
his onscreen debut in November 1981 as the son of Dr. Alan Quartermaine (Stuart Damon) and his mistress, Susan Moore (Gail Ramsey), later adopted by Alan's wife
Dr. Monica Quartermaine (Leslie Charleson). As one of the longest - running characters on the show, the role was played by various child actors from 1982 to
1986. In 2014, actor Billy Miller was cast in the role.
</item 84>

<item 85>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 85>

<item 86>
Boomhauer
Jeffrey Dexter ``Jeff ''Boomhauer III, commonly referred to as Boomhauer, is a fictional character in the Fox animated series King of the Hill. The character is
voiced by series creator Mike Judge, and is best known for his fast - paced voice and nearly incomprehensible speech.
</item 86>

<item 87>
List of American Horror Story: Roanoke characters
He offers to bring Lee to her daughter, but only for $25,000, causing an enraged Matt evicts him from their property, accusing him of being a fraud. In an
attempt to prove he is n't, he displays knowledge of Lee's oldest daughter, Emily. Lee continues to seek his services, and has him negotiate the return of
Flora. He makes a deal with the Butcher that Flora will be returned if they move out of the house. While taking an Uber back to his hotel, he sees Flora run
across the road. He abandons the Uber and pursues her in the woods, but is captured by the Butcher and her acolytes, and is killed and disemboweled for their
first sacrifice.
</item 87>

<item 88>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 88>

<item 89>
NCH Healthcare System
The NCH Healthcare System is a not-for-profit, multi-facility healthcare system located in Naples, Florida, United States. The anchor of the system is the two
hospitals (referred to as the NCH Healthcare System – Downtown Naples Hospital Campus, and the NCH Healthcare System – North Naples Hospital Campus) with a
total of 681 beds. The system operates walk-in centers and outpatient rehabilitation facilities in Naples, North Naples, Marco Island, and Bonita Springs.
Naples Diagnostic Imaging Center is an affiliate of the system. The system had 32,746 admissions, 89,189 Emergency department visits, 4,291 births, 477 open
heart surgeries, 9,493 wellness members, 566 community physicians, and 3,200 employee colleagues.
</item 89>

<item 90>
Suicide of Jason Altom
Jason Altom (6 October 1971 – 15 August 1998) was a Ph.D. student working in the research group of Nobel laureate Elias James Corey at Harvard University. He
killed himself by taking potassium cyanide in 1998, citing in his suicide note "abusive research supervisors" as one reason for taking his life. Altom was
studying a complex natural product and felt enormous pressure to finish the molecule before starting his academic career.
</item 90>

<item 91>
Fighting Tommy Riley
Fighting Tommy Riley is a 2004 American independent film that tells the story of Tommy Riley and Marty Goldberg, a boxer and his trainer, as they work to secure
a title shot for Tommy. Their plans are complicated by the unrequited feelings Marty develops for Tommy. When a big-time promoter seeks to acquire Tommy's
contract, Tommy endangers his future career because of his loyalty to Marty. Marty, seeing only one way to free Tommy to take his shot, takes his own life.
</item 91>

<item 92>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 92>

<item 93>
Kennedy Compound
Ted Kennedy also bought President Kennedy's house from his daughter, Caroline Kennedy. This house now belongs to Ted Kennedy Jr.
</item 93>

<item 94>
One Tree Hill (season 3)
The aftermath of the school shooting and the death of Jimmy Edwards force everyone in Tree Hill to examine their lives. Nathan reassesses his relationship with
Haley, while Brooke and Rachel join forces to heal the student body. Dan must deal with the ramifications of killing Keith. Lucas and Peyton consider the
implications of their kiss in the library.
</item 94>

<item 95>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 95>

<item 96>
Marinus (crater)
Marinus is a lunar impact crater that is located near the southeastern limb of the Moon. At this location it is viewed at an oblique angle from the Earth,
limiting the amount of detail that can be observed. It lies due north of the slightly larger and dark-floored crater Oken. To the east is the northern part of
the Mare Australe.
</item 96>

<item 97>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 97>

<item 98>
Federal Bureau of Prisons
Currently, the Bureau of Prisons is headed by Hugh Hurwitz, who is the current acting director. Mark S. Inch held the post from September 2017 until May 2018.
</item 98>

<item 99>
Blue Hawaii
Presley arrived in Hawaii on March 18, 1961, to prepare for a charity concert that he was performing on March 25 to raise funds for the Arizona Memorial at
Pearl Harbor. He arrived at the recording studio on March 21 to start the recording of the film's soundtrack. Three weeks later, location filming had finished,
including scenes at Waikiki Beach, Diamond Head, Mount Tantalus, and Hanauma Bay, a volcanic crater that is open to the sea, near the bedroom community of
Hawaii Kai, a few miles away from Waikiki. Following location filming, the crew returned to the Paramount lot to finish other scenes for the film. Presley would
relax during filming by giving karate demonstrations with his friend and employee, Red West, which resulted in Presley's fingers becoming bruised and swollen.
Wallis warned the female stars of the film to avoid parties hosted by Presley because they were turning up for shooting looking tired.
</item 99>

<item 100>
The Good Place
When Shawn returns and unexpectedly declares the experiment a success (due to Michael's fake reports), he orders the humans to be brought to the real Bad Place
and the neighborhood destroyed. He also promotes Michael to higher management. The group escapes with Michael's help, and they attempt to get to the Good Place
by appealing to an entity known as the ``Judge ''(Maya Rudolph), who had once created a`` Medium Place'' for exactly one person. When Michael reveals that the
Judge resides in a separate space that can only be reached by a portal in the Bad Place, the group ventures through the Bad Place offices to find it. They make
it to the portal, and Michael sacrifices himself for the others, allowing himself to be captured by Shawn.
</item 100>
=== END ITEM id=fcb41c47a25e2e84 ===
