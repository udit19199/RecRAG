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

=== ITEM id=0ff111d8dc7c84de ===
Gold sentences and facts:
Sentence 0: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 0.0: The Definitive Collection is a 1997 greatest hits compilation album
  Fact 0.1: The Definitive Collection compiles all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen
  Fact 0.2: The Definitive Collection features five hits by the Raspberries, a power pop group Eric Carmen led in the early 1970s
  Fact 0.3: The Definitive Collection contains Eric Carmen's versions of two major hits he wrote for Shaun Cassidy
  Fact 0.4: The Definitive Collection contains two popular songs from the movie Dirty Dancing
  Fact 0.5: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'
Sentence 1: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 1.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States
  Fact 1.1: The population of Cleveland, North Carolina was 871 at the 2010 census
Sentence 2: ``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987). The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top 100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
  Fact 2.0: 'Hungry Eyes' is a song performed by American artist Eric Carmen
  Fact 2.1: Eric Carmen is a former member of the band Raspberries
  Fact 2.2: 'Hungry Eyes' was featured in the film Dirty Dancing (1987)
  Fact 2.3: 'Hungry Eyes' was recorded at Beachwood Studios in Beachwood, Ohio in 1987
  Fact 2.4: 'Hungry Eyes' peaked at number 4 on the Billboard Hot 100 chart
  Fact 2.5: 'Hungry Eyes' peaked at number 3 on the Cash Box Top 100 in 1988
  Fact 2.6: 'Hungry Eyes' is a power ballad
  Fact 2.7: 'Hungry Eyes' was not released commercially in the UK
  Fact 2.8: 'Hungry Eyes' peaked at number 82 in the UK in January 1988
  Fact 2.9: 'Hungry Eyes' charted in the UK purely on import sales
Sentence 3: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 3.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina
  Fact 3.1: Gold Hill is near the Cabarrus County line
  Fact 3.2: Gold Hill is situated near the Yadkin River
  Fact 3.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road
  Fact 3.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century

Retrieved items:
<item 1>
Granger, Texas
Granger is a city in Williamson County, Texas, United States. The population was 1,419 at the 2010 census. Granger was the site for the 2010 remake of the movie
True Grit, as well as an episode of the NBC drama Revolution.
</item 1>

<item 2>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 2>

<item 3>
I Cross My Heart
``I Cross My Heart ''Single by George Strait from the album Pure Country B - side`` You're Right, I'm Wrong'' Released September 28, 1992 Recorded April 16,
1992 Genre Country Length 3: 30 Label MCA Nashville 54478 Songwriter (s) Steve Dorff, Eric Kaz Producer (s) Tony Brown George Strait singles chronology ``So
Much Like My Dad ''(1992)`` I Cross My Heart'' (1992) ``Heartland ''(1993)`` So Much Like My Dad'' (1992) ``I Cross My Heart ''(1992)`` Heartland'' (1993)
</item 3>

<item 4>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 4>

<item 5>
Oklahoma, Clearfield County, Pennsylvania
Oklahoma is a census-designated place located in Sandy Township, Clearfield County, in the state of Pennsylvania. As of the 2010 census the population was 782.
It is bordered to the northwest by the city of DuBois.
</item 5>

<item 6>
Father of Four in the Country
Father of Four in the Country () is a 1955 Danish family film directed by Alice O'Fredericks. It was produced under the ASA Film studio banner.
</item 6>

<item 7>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 7>

<item 8>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 8>

<item 9>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 9>

<item 10>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 10>

<item 11>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 11>

<item 12>
The Last Song
At seventeen, Veronica ``Ronnie ''Miller (Miley Cyrus) remains as rebellious as she was the day her parents divorced and her father moved to North Carolina
three years prior. Once a classical piano child prodigy under the tutelage of her father, Steve Miller (Greg Kinnear), Ronnie now ignores the instrument and has
not spoken with her father since he left. While Juilliard School has been interested in her since she was young, Ronnie refuses to attend.
</item 12>

<item 13>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 13>

<item 14>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 14>

<item 15>
Grease (film)
In the summer of 1958, greaser Danny Zuko and sweet Australian girl Sandy Olsson meet at the beach and fall in love. When the summer comes to an end, Sandy,
whose family is returning to Australia, worries that they might never meet again, but Danny tells her that their love is ``only the beginning. ''At the
beginning of the new school year at Rydell High School (`` Grease''), Danny reunites with his fellow gang members, the T - Birds, of whom his best friend
Kenickie, along with Doody, Sonny, and Putzie are members. Meanwhile, unbeknownst to Danny, Sandy arrives at school, with her family's plans having changed,
with her new friend Frenchy, a member of the Pink Ladies. Other Pink Ladies Rizzo, Marty, and Jan also arrive, excited to be seniors, as does Patty Simcox, a
high - achieving cheerleader.
</item 15>

<item 16>
Mike Dow
Mike Dow was born in South Carolina and was raised as a foster child. He had a troubled childhood. His father left his family when he was ten and his mother
suffered from mental illness. As a consequence Mike became a ward of the state. Later at about the age of fourteen, he was taken in by his maternal grandfather,
Henry Gainous.
</item 16>

<item 17>
Look Who's Talking
Look Who's Talking is a 1989 American romantic comedy film written and directed by Amy Heckerling, and stars John Travolta and Kirstie Alley. Bruce Willis plays
the voice of Mollie's son, Mikey. The film features George Segal as Albert, the illegitimate father of Mikey.
</item 17>

<item 18>
The Bodyguard (1992 film)
Frank, Rachel, Rachel's driver Henry (Christopher Birt), Rachel's son Fletcher (DeVaughn Nixon), and her sister Nicki (Michele Lamar Richards) then travel to a
large lakefront cabin in the mountains, the home of Frank's father, Herb (Ralph Waite). The next day, Fletcher is almost killed when a bomb explodes inside the
boat he rode moments before. After finding footprints around the cabin and sabotaged automobiles, Frank realizes that Rachel's stalker has followed them. After
securing the house for the night, Frank learns that Rachel's obsessive stalker and the person trying to kill her are not the same person. Angry and drunk, Nicki
admits that during a drug - induced fit of jealousy she hired a hitman to kill Rachel, but that the letters from the stalker came before that. However, she can
not call it off because she does not know the killer's identity.
</item 18>

<item 19>
Petticoat Junction
Curt Massey sang the Petticoat Junction theme song. The song was composed by Massey and Paul Henning. Flatt and Scruggs recorded a version of the song
``Petticoat Junction ''.
</item 19>

<item 20>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 20>

<item 21>
Casey's Shadow
Casey's Shadow is a 1978 drama Metrocolor film directed by Martin Ritt and starring Walter Matthau. The film was based on a short story in "Ruidoso" (published
April 29,1974, in The New Yorker magazine) by John McPhee. Much of the exterior shots were done in the town of Opelousas, LA (20 miles north of Lafayette, LA).
</item 21>

<item 22>
Little Miss Sunshine
Little Miss Sunshine is a 2006 American comedy-drama road film and the directorial debut of the husband-wife team of Jonathan Dayton and Valerie Faris. The
screenplay was written by first-time writer Michael Arndt. The film stars Greg Kinnear, Steve Carell, Toni Collette, Paul Dano, Abigail Breslin, and Alan Arkin,
and was produced by Big Beach Films on a budget of US$8 million. Filming began on June 6, 2005 and took place over 30 days in Arizona and Southern California.
</item 22>

<item 23>
John Breathitt
John Breathitt (September 9, 1786 – February 21, 1834) was the 11th Governor of Kentucky. He was the first Democrat to hold this office and was the second
Kentucky governor to die in office. Shortly after his death, Breathitt County, Kentucky was created and named in his honor.
</item 23>

<item 24>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 24>

<item 25>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 25>

<item 26>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 26>

<item 27>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 27>

<item 28>
Hunts Run
Hunts Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson
Township. Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain
Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, the Morris
association, and the Oquaga association.
</item 28>

<item 29>
Theme from The Dukes of Hazzard (Good Ol' Boys)
``Theme from The Dukes of Hazzard (Good Ol 'Boys) ''Single by Waylon Jennings from the album Music Man B - side`` It's Alright'' Released August 1980 Format 7
''Recorded 1980 Genre Country Length 2: 06 Label RCA 12067 Songwriter (s) Waylon Jennings Producer (s) Richie Albright Waylon Jennings singles chronology
``Clyde'' (1980)`` Theme from The Dukes of Hazzard (Good Ol' Boys) ''(1980) ``Storms Never Last'' (1981)`` Clyde ''(1980) ``Theme from The Dukes of Hazzard
(Good Ol 'Boys)'' (1980)`` Storms Never Last ''(duet with Jessi Colter) (1981)
</item 29>

<item 30>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 30>

<item 31>
Devil's Angels
Devil's Angels (also known as The Checkered Flag) is a 1967 American outlaw biker film written by Charles B. Griffith and directed by Daniel Haller. It stars
John Cassavetes.
</item 31>

<item 32>
Race with the Devil
Race with the Devil is a 1975 American action horror film directed by Jack Starrett, written by Wes Bishop and Lee Frost, and starring Peter Fonda, Warren
Oates, Loretta Swit, and Lara Parker. This was the second of three films Fonda and Oates would star in together ("The Hired Hand" (1971) was their first, and
"92 in the Shade" (1975) was their third). "Race with the Devil" is a hybrid of the horror, action, and car chase genres.
</item 32>

<item 33>
Freaky Friday (2003 film)
Anna Coleman is an average teenager with a stressful life due to her stodgy widowed mother, Tess, and annoying younger brother, Harry. The conflicts revolve
around: Tess's upcoming second marriage to Ryan, which Anna is not emotionally ready for due to her father's death three years before; Anna's pop rock band -
Pink Slip - which Tess hates because according to Anna, she thinks that they are all noise; Anna's claims about her archrival, Stacey Hinkhouse, who does n't
stop tormenting her and has Tess convinced that she and Anna are still best friends like they used to be; and her sadistic English teacher, Mr. Elton Bates, who
gives her an ``F ''on everything she does no matter how hard she tries. Tess also disapproves of Anna's crush, Jake, an older student. To make matters worse,
Anna gets detention twice during the school day. One for backtalking to Mr. Bates in the hallway, and another for hitting Stacey in the back with a volleyball
on purpose during physical education after Stacey did it multiple times to her on purpose and got away scot free.
</item 33>

<item 34>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 34>

<item 35>
Gold Hill Township, Gallatin County, Illinois
Gold Hill Township is one of ten townships in Gallatin County, Illinois, USA. As of the 2010 census, its population was 1,708 and it contained 811 housing
units.
</item 35>

<item 36>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 36>

<item 37>
Diehls Covered Bridge
The Diehls Covered Bridge, also known as Turner's Bridge, is a historic wooden covered bridge located at Harrison Township in Bedford County, Pennsylvania. It
is a , Burr Truss bridge with a shallow gable roof, constructed in 1892. It crosses the Raystown Branch Juniata River. It is one of 15 historic covered bridges
in Bedford County.
</item 37>

<item 38>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 38>

<item 39>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 39>

<item 40>
Heaven Help the Child
Heaven Help the Child is the 1973 album by country singer-songwriter Mickey Newbury. The album was Newbury's third consecutive release recorded at Cinderella
Studios. Noted for its dramatic remakes of four previous Newbury songs: "Sweet Memories", "Good Morning Dear" from "Harlequin Melodies", "Sunshine" from "Sings
His Own" and "San Francisco Mabel Joy" from "Looks Like Rain", the album is considered equal among Newbury's acclaimed "Looks Like Rain" and "Frisco Mabel Joy".
Apart from its definitive versions of three of Newbury's early songwriting hits, the album is also acclaimed for its title track, with its multi-generational
narrative, the haunting "Cortelia Clark," and the bluegrass classic "Why You Been Gone So Long." In his AllMusic review of the LP, Thom Jurek declares,
"Newbury, for the third time in as many recording sessions, came up with a record that defies categorization. And for the third time in a row, he had done the
impossible, created a masterpiece, a work of perfection."
</item 40>

<item 41>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 41>

<item 42>
Baby Driver
Fleeing Atlanta, Baby and Debora run into a police roadblock. Debora prepares to ram it, but Baby stops her and surrenders, telling her she does not belong in
the world of crime. At Baby's trial, Joseph, Debora, and several people Baby saved during the robberies testify in his defense. Baby is sentenced to 25 years in
prison with a parole hearing after five years. He receives postcards from Debora, who promises to wait for him. Baby is released and finds Debora waiting, and
they kiss.
</item 42>

<item 43>
If You See Him/If You See Her
``If You See Him / If You See Her ''is a song written by Terry McBride, Jennifer Kimball and Tommy Lee James, and recorded by American country music artist Reba
McEntire, along with the duo Brooks & Dunn. It served as the title track to each artist's respective 1998 albums (If You See Him for Reba, and If You See Her
for Brooks & Dunn), both released on June 2 of that year. The song was concurrently promoted and distributed by both artists' labels: MCA Nashville and Arista
Nashville, then the respective labels for McEntire and Brooks & Dunn. It is the only single to feature both Kix Brooks & Ronnie Dunn on vocals.
</item 43>

<item 44>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 44>

<item 45>
My Father's Eyes (song)
The song is inspired by the fact that Clapton never met his father, who died in 1985. Describing how Clapton wishes he knew his father, ``My Father's Eyes
''also refers to Clapton's son Conor, who died at age four after falling from an apartment window.`` In it I tried to describe the parallel between looking in
the eyes of my son, and the eyes of the father that I never met, through the chain of our blood'', said Clapton in his autobiography.
</item 45>

<item 46>
Erin Pitt
Pitt was born in Hamilton, Ontario, one of six siblings. She has two sisters and three brothers. She has attended the Hamilton Academy of Performing Arts, where
she studies acting, singing and dancing, and has performed with the Hamilton City Ballet.
</item 46>

<item 47>
Back to the Future (soundtrack)
``The Washington Post ''- Composed by John Philip Sousa`` Mr. Sandman'' - Performed by The Four Aces ``The Ballad of Davy Crockett ''- Performed by Fess
Parker`` Pledging My Love'' - Performed by Johnny Ace ``Out the Window ''- Performed by Edward Van Halen
</item 47>

<item 48>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 48>

<item 49>
Zhejiang
The eleven prefecture-level divisions of Zhejiang are subdivided into 90 county-level divisions (36 districts, 20 county-level cities, 33 counties, and one
autonomous county). Those are in turn divided into 1,570 township-level divisions (761 towns, 505 townships, 14 ethnic townships, and 290 subdistricts).
Hengdian belongs to Jinhua, which is the largest base of shooting films and TV dramas in China. Hengdian is called "China's Hollywood".
</item 49>

<item 50>
The Dukes of Hazzard (film)
After retrieving the General Lee before Rosco can, the Dukes go to Atlanta to visit a local university geology lab, meeting up with Katie - Lynn Johnson (Nikki
Griffin), a Hazzard county girl and the Dukes' love interest, and her Australian roommate Annette (Jacqui Maxwell). At the lab, they discover Boss Hogg's
intentions of turning the county into a strip coalmine. They are later arrested by Atlanta Police after running from campus police. Back in Hazzard, Daisy
learns, with the help of Sheriff Deputy Enos Strate (Michael Weston), that Billy Prickett has been hired by Boss Hogg to participate in the Rally as a ringer.
Boss Hogg then heads to Atlanta where he informs the Duke boys, in lock - up, that they are too late to stop him and reveals that the vote on Hogg's proposition
is at the same time as the rally, explaining Billy Prickett's involvement. During a transfer from detainment, Daisy helps the boys escape from the patrol car
and they speed home to try to inform the townsfolk, escaping Atlanta Police, and the Georgia State Patrol after Bo out - maneuvers the city cops.
</item 50>

<item 51>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 51>

<item 52>
The Dukes of Hazzard (film)
Cousins Bo (Seann William Scott), Luke (Johnny Knoxville), and Daisy Duke (Jessica Simpson) run a moonshine business for their Uncle Jesse (Willie Nelson) in
Hazzard County, Georgia. The cousins' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the ``General Lee
''. Along the way, the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg, widely known as`` Boss Hogg'' (Burt Reynolds), and his
willing but dimwitted henchman, Sheriff Rosco P. Coltrane (M.C. Gainey).
</item 52>

<item 53>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 53>

<item 54>
Jackson Township, Randolph County, Indiana
Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250
housing units.
</item 54>

<item 55>
Imitation of Life (1959 film)
The cast also features Sandra Dee, Dan O'Herlihy, Susan Kohner, Robert Alda and Juanita Moore as Annie Johnson. Kohner and Moore received Academy Award
nominations for their performances. Gospel music star Mahalia Jackson appears as a church choir soloist.
</item 55>

<item 56>
Lake George, New York
Lake George is a town in Warren County, New York, United States. The population was 3,578 at the 2000 census. The town is named after the lake, Lake George.
Within the town is a village also named Lake George. The town is part of the Glens Falls Metropolitan Statistical Area.
</item 56>

<item 57>
Stoney Creek Township, Henry County, Indiana
Stoney Creek Township is one of thirteen townships in Henry County, Indiana, United States. As of the 2010 census, its population was 817 and it contained 348
housing units.
</item 57>

<item 58>
Browns Valley Township, Big Stone County, Minnesota
Browns Valley Township is a township in Big Stone County, Minnesota, United States. The population was 438 as of the 2000 census.
</item 58>

<item 59>
Douglas Fairbairn
Born Douglas Behl in Elmira, New York, to Jean Melissa "Missy" (née Fairbairn) and Martin E. Behl. His father was born in Westphalen, Germany, and came to
America as a toddler. His mother was born in Huntsville, Ontario, Canada. His parents moved around a lot, married in Cleveland, Ohio in 1918, they lived in
Pennsylvania, New York, and New Jersey. His parents got a divorce when he was a child and he never saw his father again. (His father moved back to New York City
and later died in Santa Barbara, California in 1967.) His mother later remarried, to Wesley Hibbard Bunce, and they moved to Coconut Grove, Florida in 1938.
After going by Douglas Bunce for a time, although not officially, he legally changed his last name to his mother's maiden name in 1955.
</item 59>

<item 60>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 60>

<item 61>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 61>

<item 62>
Billy Hill (band)
Billy Hill was an American country music group founded by singer/songwriter/guitarists Dennis Robbins, Bob DiPiero and John Scott Sherrill, along with Reno
Kling (bass guitar) and Martin Parker (drums). Before the group's foundation, Robbins had been a member of The Rockets (later The Detroit Wheels), and Kling
played bass for Steve Earle. Sherrill and Robbins alternated as lead vocalists, but credited the frontman role to a fictional character named Billy Hill and
wrote a biography on the character.
</item 62>

<item 63>
Born in the U.S.A. (song)
``Born in the U.S.A. ''is a 1984 song written and performed by Bruce Springsteen, and released on the album of the same name. One of Springsteen's best - known
singles, Rolling Stone ranked the song 275th on their list of`` The 500 Greatest Songs of All Time'', and in 2001, the RIAA's Songs of the Century placed the
song 59th (out of 365). The song addresses the harmful effects of the Vietnam War on Americans and the treatment of Vietnam veterans upon their return home. It
is an ironic retort to the indifference and hostility with which Vietnam veterans were met.
</item 63>

<item 64>
Where the Heart Is (2000 film)
After... 17 - year - old and seven months pregnant Novalee Nation (Natalie Portman) is abandoned by boyfriend Willy Jack Pickens (Dylan Bruno) at the local
Walmart in Sequoyah when she uses the restroom and buys new shoes, she meets Thelma ``Sister ''Husband (Stockard Channing) who presents her with a buckeye tree,
and Moses Whitecotton (Keith David), a local photographer who advises her to give her baby a strong name. A sickly and homeless Novalee is forced to live in the
Walmart, undetected. Novalee is also acquainted with surly librarian Forney Hull (James Frain) who looks after his alcoholic sister Mary Elizabeth (Margaret
Hoard). During a thunderstorm Novalee, alone at Walmart, goes into labor. Forney, who is now in awe of Novalee, smashes through the Walmart window to help
deliver her child whom she names Americus. Novalee instantly becomes a media darling, and in hospital is befriended by Nurse Lexie Coop (Ashley Judd).
</item 64>

<item 65>
Happiness Is You
Happiness Is You is the 24th album by country singer Johnny Cash, released on Columbia Records in 1966 (see 1966 in music). It contains, among others, "Guess
Things Happen That Way", a re-recording of one of Cash's earliest Sun songs. The record reached No. 10 on the Country charts. The LP was originally to be titled
"That's What You Get For Lovin' Me", taking its title from the Gordon Lightfoot tune included in the album, and promo copies and some early commercial pressings
show this title on the label.
</item 65>

<item 66>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 66>

<item 67>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 67>

<item 68>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 68>

<item 69>
Green Township, Randolph County, Indiana
Green Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 957 and it contained 404 housing units.
</item 69>

<item 70>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 70>

<item 71>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 71>

<item 72>
Crockett County
Crockett County is the name of two counties in the United States, both named for frontiersman and politician Davy Crockett:
</item 72>

<item 73>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 73>

<item 74>
Jacob Berger
After studying at the Tisch School of the Arts at New York University and a first short film titled "A Name for Her Desire", Jacob Berger filmed his first
full-length motion picture, "Angels", in Barcelona, with Steve Weber, Belinda Becker, Féodor Atkine and Angela Molina. The film was presented for official
competition at the Berlin International Film Festival in 1990.
</item 74>

<item 75>
Lee Vining, California
Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located
south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of
the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that
(1980) it was 315.
</item 75>

<item 76>
Tears of the Sun
Willis produced "Tears of the Sun" through Cheyenne Enterprises, his production company, and took the title from an early sub–title for "Live Free or Die Hard",
the fourth film in the "Die Hard" series. He filmed the sequel on the condition that he could use its sub-title for his SEALs war film. The cast of "Tears of
the Sun" includes actual African refugees living in the United States.
</item 76>

<item 77>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 77>

<item 78>
Charles Mingus
Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los
Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United
States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German
American, African American, and Native American.
</item 78>

<item 79>
Near the Rainbow's End
Near the Rainbow's End is a 1930 American western directed by J. P. McGowan for Tiffany Productions. The film stars Bob Steele in his talking picture debut as a
singing cowboy, Lafe McKee and Al Ferguson and was commercially released in the United States on 10 June 1930.
</item 79>

<item 80>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 80>

<item 81>
Home Alone Tonight
``Home Alone Tonight ''is a song recorded by American country music artist Luke Bryan as a duet with Karen Fairchild of American country music group Little Big
Town for his fifth studio album, Kill the Lights (2015). Upon the release of the album, the song entered the Billboard Hot Country Songs chart at number 33 on
the strength of digital downloads. It was serviced to American country radio on November 23, 2015 as the album's third official single.
</item 81>

<item 82>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 82>

<item 83>
Johnson Village, Colorado
Johnson Village is a small unincorporated community and census-designated place located in central Chaffee County, Colorado, in the United States. As of the
2010 census it had a population of 246.
</item 83>

<item 84>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 84>

<item 85>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 85>

<item 86>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 86>

<item 87>
Edward Furlong
Edward Walter Furlong (born August 2, 1977) is an American actor and musician. Furlong won Saturn and MTV Movie Awards for his breakthrough performance as John
Connor in Terminator 2: Judgment Day (1991). The following year he gave an Independent Spirit Award - nominated turn opposite Jeff Bridges in American Heart,
and earned a second Saturn Award nomination for his work in Pet Sematary Two. He won a Young Artist Award for his performance alongside Kathy Bates in A Home of
Our Own (1993), and shared a further ensemble nomination with the cast of the film.
</item 87>

<item 88>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 88>

<item 89>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 89>

<item 90>
Baranya County
The county lies in southern Hungary, on the border with Croatia. The River Drava forms part of its southern border, and the River Danube its eastern border. It
shares borders with the Hungarian counties Somogy, Tolna, and Bács-Kiskun. The capital of Baranya county is Pécs.
</item 90>

<item 91>
The Tattooed Stranger
The Tattooed Stranger is a 1950 American crime film noir shot on location in New York City, directed by Edward Montagne, and starring John Miles, Patricia Barry
(listed as Patricia White in the credits), Walter Kinsella and Frank Tweddell. The picture was one of the first films featuring Jack Lord, who went on to star
in the television series "Hawaii Five-O". It was John Miles' final film appearance.
</item 91>

<item 92>
Kis-Küküllő County
Kis-Küküllő was an administrative county (comitatus) of the Kingdom of Hungary. Its territory is now in central Romania (central Transylvania). Kis-Küküllő is
the Hungarian name for the Târnava Mică River. The capital of the county was "Dicsőszentmárton" (now Târnăveni).
</item 92>

<item 93>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 93>

<item 94>
The Bronx
Mid-20th century movies set in the Bronx portrayed densely settled, working-class, urban culture. Hollywood films such as From This Day Forward (1946), set in
Highbridge, occasionally delved into Bronx life. Paddy Chayefsky's Academy Award-winning Marty was the most notable examination of working class Bronx life was
also explored by Chayefsky in his 1956 film The Catered Affair, and in the 1993 Robert De Niro/Chazz Palminteri film, A Bronx Tale, Spike Lee's 1999 movie
Summer of Sam, centered in an Italian-American Bronx community, 1994's I Like It Like That that takes place in the predominantly Puerto Rican neighborhood of
the South Bronx, and Doughboys, the story of two Italian-American brothers in danger of losing their bakery thanks to one brother's gambling debts.
</item 94>

<item 95>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 95>

<item 96>
Forrest Gump
In 1951 in Greenbow, Alabama, young Forrest is fitted with leg braces to correct a curved spine, and is not able to walk. He lives alone with his mother, who
runs a boarding house out of their home that attracts many tenants, including a young Elvis Presley, who plays the guitar for Forrest and incorporates his jerky
dance movements into his famous performances. On the first day in school, Forrest meets a girl  called Jenny Curran, and the two become good friends.
</item 96>

<item 97>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 97>

<item 98>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 98>

<item 99>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 99>

<item 100>
Danny Murphy (second baseman)
Daniel Francis Murphy (August 11, 1876 in Philadelphia, Pennsylvania – November 22, 1955 in Jersey City, New Jersey) was a second baseman in Major League
Baseball from 1900 to 1915. He managed the Jersey City Skeeters in 1919.
</item 100>
=== END ITEM id=0ff111d8dc7c84de ===

=== ITEM id=000b3fea5b9779f0 ===
Gold sentences and facts:
Sentence 0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 0.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance".
  Fact 0.1: Literacy increased during the Carolingian Renaissance.
  Fact 0.2: Development in the arts increased during the Carolingian Renaissance.
  Fact 0.3: Development in architecture increased during the Carolingian Renaissance.
  Fact 0.4: Development in jurisprudence increased during the Carolingian Renaissance.
  Fact 0.5: Liturgical studies developed during the Carolingian Renaissance.
  Fact 0.6: Scriptural studies developed during the Carolingian Renaissance.
  Fact 0.7: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 0.8: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 0.9: Charlemagne's chancery made use of a new script today known as Carolingian minuscule.
  Fact 0.10: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 0.11: Charlemagne sponsored changes in church liturgy.
  Fact 0.12: Charlemagne imposed the Roman form of church service on his domains.
  Fact 0.13: Charlemagne sponsored the use of the Gregorian chant in liturgical music for the churches.
  Fact 0.14: An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 0.15: The copying and dissemination of basic works was done with the aim of encouraging learning.
  Fact 0.16: New works on religious topics were produced.
  Fact 0.17: New schoolbooks were produced.
  Fact 0.18: Grammarians of the period modified the Latin language from the Classical Latin of the Roman Empire into a more flexible form.
  Fact 0.19: The modified Latin was made to fit the needs of the church and government.
  Fact 0.20: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
Sentence 1: Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to Hildegard.
  Fact 1.0: Rotrude, also referred to as Hruodrud/Hruodhaid, was a Frankish princess.
  Fact 1.1: Rotrude lived from 775/778 to 6 June 810.
  Fact 1.2: Rotrude was the second daughter of Charlemagne.
  Fact 1.3: Rotrude was the daughter of Charlemagne from his marriage to Hildegard.
Sentence 2: Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''. Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
  Fact 2.0: Sylvester is a name derived from the Latin adjective silvestris meaning "wooded" or "wild".
  Fact 2.1: The Latin adjective silvestris derives from the noun silva meaning "woodland".
  Fact 2.2: Classical Latin spells this name with i.
  Fact 2.3: In Classical Latin, y represented a separate sound distinct from i.
  Fact 2.4: The y sound was not a native Latin sound but was used in transcriptions of foreign words.
  Fact 2.5: After the Classical period, y came to be pronounced as i.
  Fact 2.6: Spellings with Sylv- in place of Silv- date from after the Classical period.

Retrieved items:
<item 1>
Friedrich Christian, Margrave of Meissen
Albert Leopold Friedrich Christian Sylvester Anno Macarius, Prince of Saxony, Duke of Saxony, Margrave of Meissen (31 December 1893 – 9 August 1968) was the
second son of Frederick Augustus III, the last reigning king of Saxony before the abolition of the monarchy in 1918. Upon his father's death in 1932, he became
the head of the Royal House of Saxony. He was Captain à la suite in the Royal Bulgarian Infantry, and Grand Master of the Order of the Rue Crown, and also a
Knight in the Order of the Black Eagle and Knight Grand Cross in the Sovereign Military Order of Malta. As head of the House of Wettin after 1932, he styled
himself as "Friedrich Christian, Margrave of Meissen".
</item 1>

<item 2>
Heinrich Lossow
Heinrich Lossow's father was Arnold Hermann Lossow, a Bremen sculptor. His father moved to Munich in 1820 to study under Ernst Mayer. In Munich, Arnold Hermann
Lossow married and had three children: Carl Lossow in 1835, Friedrich Lossow in 1837, and Heinrich Lossow in 1843. The three boys had an affinity for art; Carl
became a historical painter, while Friedrich became a wildlife painter. Heinrich would outlive all of his siblings.
</item 2>

<item 3>
Julia the Younger
Her younger sister Agrippina the Elder and youngest full brother, Marcus Vipsanius Agrippa Postumus, were named after their natural father only until Agrippa
Postumus was adopted by Augustus as "Marcus Julius Caesar Agrippa Postumus". Likewise, her eldest half-sisters, Vipsania Agrippina and Vipsania Marcella, were
named after their father. Her younger half-brother, unnamed in contemporary sources, was later sometimes dubbed "Tiberillus," after his father Tiberius, and
died young.
</item 3>

<item 4>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 4>

<item 5>
Sylvester
Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''.
Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions
of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
</item 5>

<item 6>
Julia Livilla
Julia Livilla was the youngest great-granddaughter of Emperor Augustus, great-niece and adoptive granddaughter of the Emperor Tiberius, sister of the Emperor
Caligula, niece of the Emperor Claudius, and through her eldest sister Agrippina the Younger, maternal aunt of the Emperor Nero. In most ancient literary
sources, on inscriptions and on coins, she is simply called "Julia". It is possible that she dropped the use of her cognomen after the "damnatio memoriae" of
her paternal aunt Livilla (sister of Germanicus and Claudius) after whom she was named. However, on her sepulchral inscription, she is explicitly named
"Livilla, daughter of Germanicus", which suggests that in her time she was called either "Julia" or "Livilla".
</item 6>

<item 7>
Henry William Stiegel
Stiegel was the eldest of six children born to John Frederick and Dorothea Elizabeth Stiegel in the Free Imperial City of Cologne. He immigrated to British
North America in 1750 with his mother and younger brother, Anthony (his father and other siblings had died). The Stiegels sailed on a ship known as the "Nancy",
and arrived in Philadelphia, Pennsylvania on August 31, 1750.
</item 7>

<item 8>
Greeks
Greek surnames were widely in use by the 9th century supplanting the ancient tradition of using the father’s name, however Greek surnames are most commonly
patronymics. Commonly, Greek male surnames end in -s, which is the common ending for Greek masculine proper nouns in the nominative case. Exceptionally, some
end in -ou, indicating the genitive case of this proper noun for patronymic reasons. Although surnames in mainland Greece are static today, dynamic and changing
patronymic usage survives in middle names where the genitive of father's first name is commonly the middle name (this usage having been passed on to the
Russians). In Cyprus, by contrast, surnames follow the ancient tradition of being given according to the father’s name. Finally, in addition to Greek-derived
surnames many have Latin, Turkish and Italian origin.
</item 8>

<item 9>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 9>

<item 10>
Rotrude
Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to
Hildegard.
</item 10>
=== END ITEM id=000b3fea5b9779f0 ===
