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

=== ITEM id=7d724f4541824088 ===
Gold sentences and facts:
Sentence 0:  Levitt & Sons developed the Monmouth Heights section from 1965-1969.
  Fact 0.0: Levitt & Sons developed the Monmouth Heights section from 1965 to 1969.
Sentence 1:  The company is most famous for having built the town of Levittown, New York.
  Fact 1.0: Levitt & Sons is most famous for having built the town of Levittown, New York.

Retrieved items:
<item 1>
Oakland Mills, New Jersey
Oakland Mills is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 The area is named for Oakland Mill, a mill along the Manalapan Brook operated by the Boo family.

 Some areas within the Manalapan Brook valley and surround forestland are preserved while the remainder of the area surrounding Oakland Mills has since been
developed into housing developments.
</item 1>

<item 2>
Riverton, New York
However, only a small portion of this was built along Scottsville-West Henrietta Rd.

 Created as part of the community were Riverton Knolls, a moderately priced townhouse subdivision, the Riverton Golf Club, a small 9-hole golf course, and the
Riverton Park, which included a playground, baseball diamond, river front benches, walking trail, and a volleyball court.

 Also nestled in a bend in the Genesee was a 28 acre forested nature park.
</item 2>

<item 3>
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 3>

<item 4>
Taylors Mills, New Jersey
Taylors Mills is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 The main road that runs through the area is named for the community, Taylors Mills Road.
</item 4>

<item 5>
Riverview, New Brunswick
Riverview is a Canadian town in Albert County, New Brunswick, Canada.

 Riverview is located on the south side of the Petitcodiac River, across from the larger cities of Moncton and Dieppe.

 Riverview has an area of 34 km2 , and a population density of 564.6 PD/km2 .

 Riverview's slogan is "A Great Place To Grow".

 With a population of 19,667, Riverview is the fifth largest municipality in New Brunswick, having a larger population than the cities of Edmundston, Bathurst,
Campbellton, and Miramichi, despite its designation of "town".
</item 5>

<item 6>
Levitt &amp; Sons
Levitt & Sons was a real estate development company founded by Abraham Levitt and later managed by his son William Levitt.

 The company is most famous for having built the town of Levittown, New York.

 The company's designs and building practices totally revolutionized the entire Home Building Industry and altered America's landscape with massive suburban
communities.
</item 6>

<item 7>
Miracle Mile (Manhasset)
The Miracle Mile is a prominent shopping district in Manhasset on the North Shore of Long Island in Nassau County, New York.

 The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
</item 7>

<item 8>
Ellendale, Delaware
Ellendale is a town in Sussex County, Delaware, United States.

 The population was 381 at the 2010 census, an increase of 16.5% since 2000.

 It is part of the Salisbury, Maryland-Delaware Metropolitan Statistical Area.

 Ellendale is the "Gateway to Delaware's Resort Beaches" because it is the town located on U.S. Highway 113, the resort area's westernmost border, and Delaware
Route 16, the resort area's northernmost border with the eastern border being the Delaware Bay and Atlantic Ocean and the southern border being the state line
with Maryland.

 Ellendale is home to the Philadelphia Bible College and the Harbor Christian Academy.
</item 8>

<item 9>
Hanbys Corner, Delaware
Hanbys Corner is an unincorporated community in New Castle County, Delaware, United States.

 It is located at the intersection of Delaware Route 3 (Marsh Road) and Delaware Route 92 (Naamans Road), in Brandywine Hundred.

 The area is named for Richard G. Hanby, who first purchased the 125 acre parcel from the descendants of William Penn in 1753.

 His descendants included several notable figures in the local political scene including Samuel Winfield Hanby (1817-1892) who was elected as a State
Representative in 1874, Jacob Klose Hanby (1839-1932) who was Samuel's son and was elected State Representative in 1904, Robert Johnson Hanby (1834-1898), who
served in the 124th PA infantry during the Civil War and was elected State Senator in 1896, and Florence Wood Hanby (1870-1963), who was Robert's
daughter-in-law and was the first woman elected to the Delaware House of Representatives in 1924.

 In addition Wayne Hanby and James Hanby have both served as Justices of the Peace for New Castle County.
</item 9>

<item 10>
Monmouth Heights at Manalapan, New Jersey
Monmouth Heights at Manalapan is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 Levitt & Sons developed the Monmouth Heights section from 1965-1969.

 Residents of the 685 homes in the development are required to join the Monmouth Heights Community Association, which provides pools and other amenities.
</item 10>

<item 11>
History of the New Jersey State Constitution
Originally, the state of New Jersey was a single British colony, the Province of New Jersey.

 After the English Civil War, Charles II assigned New Jersey as a proprietary colony to be held jointly by Sir George Carteret and John Berkeley, 1st Baron
Berkeley of Stratton.

 Eventually, the collection of land fees, or quit-rents, from colonists proved inadequate for colonial profitability.

 Sir George Carteret sold his share of the colony to the Quakers in 1673.

 Following the sale, the land was divided into East and West Jersey.

 In 1681, West Jersey adopted a constitution.

 In 1683, East Jersey adopted one as well.

 In 1702, the colonies were united again under Anne, Queen of Great Britain, and adopted a constitution in 1776.
</item 11>

<item 12>
Manhasset Stable
The Manhasset Stable was the "nom de course" for an American Thoroughbred horse racing stable established in the early 1930s by Joan Whitney Payson, founder of
the New York Mets baseball team and a member of the prominent New York City Whitney family who have been major figures in the sport for more than one hundred
years.

 Joan Payson named the stable for Manhasset, New York where she grew up.
</item 12>

<item 13>
Monmouth Heights at Marlboro, New Jersey
Monmouth Heights at Marlboro is an unincorporated community located within Marlboro Township in Monmouth County, New Jersey, United States.

 The housing development was created in the 1960s by Levitt & Sons though some protests occurred by long-time residents of Marlboro Township at the time of its
creation.

 The community is located along New Jersey Route 79 across the highway from Marlboro High School.
</item 13>

<item 14>
Hanbys Corner, Delaware
The last Hanby to occupy the property, Albert T. Hanby (1881-1947), another son of Samuel, attended West Chester State College before getting his law degree
from Penn Law School.

 Albert became a Philadelphia lawyer and left his farm at Hanby's Corner to be used for the good of "all the children in Delaware".

 He and his wife created a foundation in 1945 to protect the property from further development.

 Today the YMCA operates their Hanby Camp there, and the trust provide scholarships for kids who might not otherwise be able to attend.

 In 2007 that support was over $70,000.
</item 14>

<item 15>
HMS Monmouth
Seven ships of the Royal Navy have been named HMS "Monmouth".

 Monmouth was the name of a castle and is now the name of a town in Wales; the name also recognises James Scott, 1st Duke of Monmouth, the "Black Duke".

 The first HMS "Monmouth" was named after the town but whilst the second one was being used the Monmouth Rebellion took place and this caused some concern to
the crew.

 Since that time, all of "Monmouth"s have had their names painted in black and the name and the crest are covered because of the shame of the Duke of Monmouth's
execution.

 Today the officers of the latest HMS "Monmouth" carry black handkerchiefs and the ship is known as the Black Duke.

 However the town of Monmouth still gives the freedom of the town to the ship's crew and talks of the "enduring link" between the town and the ship.
</item 15>

<item 16>
Toland, Pennsylvania
Toland is an unincorporated community in Cumberland County, Pennsylvania, United States.

 The very small village is located on Pine Grove Road, east of Mountain Creek Campground.

 Michaux State Forest, the site of Laurel Lake, Fuller Lake and Pine Grove Furnace State Park lie a few miles to the west near the intersection of Pine Grove
Road and PA route 233.

 Toland has a mailing address of Gardners Pennsylvania, because the size of the community doesn't warrant a post-office, nor an official incorporated name.

 What is now a sand pit operation was originally a clay bank mining operation that was the reason for the location of the village of Toland.

 Less than 50 people reside in the close-knit community, which was built for the clay bank company workers in the first quarter of the 20th century.

 The original community of Toland, Pennsylvania consisted of 11 duplex houses, built side by side along Pine Grove Road, with less than 0.17 of an acre of land
to each.

 Additional homes have been built since.

 When the community was originally built there was only a common well with a hand pump for all of the families to draw from.
</item 16>

<item 17>
Province of New Jersey
The Province of New Jersey was one of the Middle Colonies of Colonial America and became the U.S. state of New Jersey in 1776.

 The province had originally been settled by Europeans as part of New Netherland, but came under English rule after the surrender of Fort Amsterdam in 1664,
becoming a proprietary colony.

 The English then renamed the province after the Isle of Jersey in the English Channel.

 The Dutch Republic reasserted control for a brief period in 1673–1674.

 After that it consisted of two political divisions, East Jersey and West Jersey, until they were united as a royal colony in 1702.

 The original boundaries of the province were slightly larger than the current state, extending into a part of the present state of New York, until the border
was finalized in 1773.
</item 17>

<item 18>
Newark Bay
Newark Bay is a tidal bay at the confluence of the Passaic and Hackensack Rivers in northeastern New Jersey.

 It is home to the Port Newark-Elizabeth Marine Terminal, the largest container shipping facility in Port of New York and New Jersey, the third largest and one
of the busiest in the United States.

 An estuary, it is periodically dredged to accommodate ocean-going ships.
</item 18>

<item 19>
Riverton, New York
Riverton, New York was a planned community built in 1973 in the town of Henrietta, New York, along the Genesee River.

 Riverton was seventh of the thirteen communities receiving Federal guarantee assistance from HUD as part of their New Communities Program created by the Urban
Growth and New Community Development Act of 1970.

 $12 million was earmarked for the community.

 Riverton was supposed to encompass a 2335 acre land area bordered on the north by the New York State Thruway, on the west by the Genesee River, on the east by
East River Rd., and on the south by the Rush-Henrietta town line, with some development continuing east along Erie Station Rd.

 Original plans called for construction to occur for a 16-year period and eventually house over 25,000 people, with the community including an 18-hole golf
course, 12 swimming pools, 3 artificial lakes, a marina on the Genesee, and commercial and industrial centers.

 However, only a small portion of this was built along Scottsville-West Henrietta Rd.
</item 19>

<item 20>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 20>
=== END ITEM id=7d724f4541824088 ===

=== ITEM id=c015f328e5756b1a ===
Gold sentences and facts:
Sentence 0: Buried Country is a highly regarded documentary film, book and soundtrack album and now also a stageshow as well.
  Fact 0.0: Buried Country is a highly regarded documentary film
  Fact 0.1: Buried Country is a highly regarded book
  Fact 0.2: Buried Country is a highly regarded soundtrack album
  Fact 0.3: Buried Country is now also a stageshow
Sentence 1: South of the Border is a 2009 American documentary film directed by Oliver Stone.
  Fact 1.0: South of the Border is a documentary film
  Fact 1.1: South of the Border is American
  Fact 1.2: South of the Border is from 2009
  Fact 1.3: South of the Border was directed by Oliver Stone

Retrieved items:
<item 1>
Love Birds (musical)
Love Birds is an original musical with book, music and lyrics by Robert J. Sherman.

 The musical officially premiered at the 2015 Edinburgh Fringe Festival at The Pleasance on August 7, 2015.

 The production was directed and choreographed by Stewart Nicholls.

 Prior to the Edinburgh run, there were two previews held in London at the Lost Theatre (in Stockwell) on July 28 and 29.

 The Original Edinburgh Cast Recording was recorded on July 30 and mixed and mastered on July 31 and August 3 and was first released by SimG Records on August
12 at the Edinburgh Festival.

 Two Edinburgh previews took place on August 5 and 6 with Press Night taking place on August 8.

 The final festival performance took place on August 31.

 The show starred Ruth Betteridge, Greg Castiglioni, John Guerrasio, George Knapper, Jonny Purchase, Joanna Sawyer, Anna Stolli, Rafe Watts and Ryan Willis.
</item 1>

<item 2>
From the Sea to the Land Beyond
From The Sea to the Land Beyond: Britain's Coast on Film is a documentary feature film directed by Penny Woolcock, with an original soundtrack by British
indie-rock band British Sea Power.

 The project was originally produced by Crossover and Sheffield Doc/Fest as part of The Space project from the BBC and the Arts Council England.

 The film was edited by Alex Fry.
</item 2>

<item 3>
The Country Girl (1954 film)
The Country Girl is a 1954 American drama film directed by George Seaton and starring Bing Crosby, Grace Kelly, and William Holden.

 Adapted by George Seaton from Clifford Odets' 1950 play of the same name, the film is about an alcoholic has-been actor struggling with the one last chance
he's been given to resurrect his career.

 Seaton won the Academy Award for Best Writing, Adapted Screenplay.

 It was entered in the 1955 Cannes Film Festival.
</item 3>

<item 4>
The Colleen Bawn
The Colleen Bawn, or The Brides of Garryowen is a melodramatic play written by Irish playwright Dion Boucicault.

 It was first performed at Miss Laura Keene's Theatre, New York, on 27 March 1860 with Laura Keene playing Anne Chute and Boucicault playing Myles na Coppaleen.

 It was most recently performed in Dublin at the Project Arts Centre in July and August 2010.

 Several film versions have also been made.
</item 4>

<item 5>
Marisha Chamberlin
Marisha Anne Chamberlain (born January 6, 1952) is an American writer.

 Her most recent work, the libretto for "Mortals & Angels", a collaboration with American composer Carol Barnett, premiered at Carnegie Hall in 2016, a
companion piece to their widely produced collaborative piece, "The World Beloved: A Bluegrass Mass".

 Her stage plays, both original works and adaptations are widely produced.

 Her debut novel, "The Rose Variations", was published by Soho Press in 2009.

 Her play, "Scheherazade", won the Dramatists Guild/CBS National Award, and in her screenplay version, played on public television across the country, and was
screened at the British Film Institute Festival in the category of Best of American Public Television.
</item 5>

<item 6>
Lonely Planet (play)
Lonely Planet is a two character play written by Steven Dietz.

 The play tells the story of Jody and Carl, two gay men who live in an unnamed American city.

 The play was written during the midst of the AIDS epidemic, which is the central focus of the story, though ultimately the play sends the message that one
should pay attention to the world around them and realize its problems rather than shun it.

 The play heavily references the Eugène Ionesco comedy "The Chairs".
</item 6>

<item 7>
Simon Bent
Simon Bent is a British screenwriter and playwright, notable for work including BBC TV drama "" (2006), the screenplay for the feature film "Christie Malry's
Own Double-Entry" (2000), and the Joe Orton biographical play "Prick Up Your Ears" based on John Lahr's book.
</item 7>

<item 8>
In Country
In Country is a 1989 American drama film produced and directed by Norman Jewison, starring Bruce Willis and Emily Lloyd.

 The screenplay by Frank Pierson and Cynthia Cidre was based on the novel by Bobbie Ann Mason.

 The original music score was composed by James Horner.

 Willis earned a best supporting actor Golden Globe nomination for his role.
</item 8>

<item 9>
The Last Mile (play)
The Last Mile is a Broadway play by John Wexley that ran for 289 performances from February 13, 1930 to October 1930 at the Sam H. Harris Theatre.

 It was produced by Herman Shumlin and staged by Chester Erskine.

 It is set in the death row wing of a prison.

 The lead role of John "Killer" Mears was first played by Spencer Tracy, and it was the role that bought him to the attention of Hollywood.

 It was later played for a time by Clark Gable.

 The play was adapted into a 1932 film starring Preston Foster and into a 1959 film starring Mickey Rooney.
</item 9>

<item 10>
Hangman's Graveyard
Hangman's Graveyard is a Canadian documentary film which was originally broadcast in Canada on History Television on December 6, 2009.

 A work-in-progress screening of the film was presented at the Ontario Archaeological Society’s 36th annual symposium and as the opening film of DocFest
Stratford in October 2009.

 The film follows an archaeological investigation at Toronto's old Don Jail beginning in September 2007.

 The archaeologists uncovered a cemetery behind the jail and began a process of identifying the remains.

 In total, 15 bodies were found, and all are thought to be remains of executed inmates.

 The archaeological team is led by Dr. Ronald Williamson of Archaeological Services Inc. Produced by Canada's Ballinran Productions, the company behind the
Gemini and IFTA nominated documentary "Death or Canada", the film follows the lives of three men found in the forgotten cemetery - George Bennett, Jan Ziolko
and Frederick Davis - and examines the history of the Don Jail, capital punishment in Canada and the nation's most feared hangman, Arthur Ellis.
</item 10>

<item 11>
The Man from Snowy River (1982 film)
The Man from Snowy River is a 1982 Australian drama film based on the Banjo Paterson poem "The Man from Snowy River".

 The film had a cast including Kirk Douglas in a dual role as the brothers Harrison (a character who appeared frequently in Paterson's poems) and Spur, Jack
Thompson as Clancy, Tom Burlinson as Jim Craig, Sigrid Thornton as Harrison's daughter Jessica, Terence Donovan as Jim's father Henry Craig, and Chris Haywood
as Curly.
</item 11>

<item 12>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 12>

<item 13>
What the Butler Saw (play)
What the Butler Saw is a farce written by the English playwright Joe Orton.

 It was premièred at the Queen's Theatre in London on 5 March 1969.

 It was Orton's final play and the second to be performed after his death, following "Funeral Games" in 1968.
</item 13>

<item 14>
Marc Blitzstein
Blitzstein also composed music for films, such as "Surf and Seaweed" (1931) and "The Spanish Earth" (1937), and he contributed two songs to the original 1960
production of Hellman's play "Toys in the Attic".
</item 14>

<item 15>
Sduduzo Ka-Mbili
As a performer in S.A., Sduduzo worked in Mbongeni Ngema’s Sarafina (The Movie), starring Whoopi Goldberg, Poison Musical by David Kramer and Taliep Peterson,
Soweto Dance Theatre, directed by late Jackie Semela, Free Flight Dance Company, under the direction of Adele Blank and Christopher Kindo.In 1997, Sduduzo was
one of the three recipients for a full scholarship to train at the Alvin Ailey American Dance School in New York City.

 During his training in NYC, he was given an opportunity to create a piece (Izinhlungu Zami, My Sorrow) for the Alvin Ailey Repertory Dance Ensemble, which he
later performed for the company.

 In 1999, he toured the US with Donald Byrd’s Harlem Nutcracker before establishing a song and dance JUXTAPOWER production, representative of the South African
culture.

 Juxtapower eventually developed into a touring production that travelled extensively throughout the USA.
</item 15>

<item 16>
Clinton Walker
Clinton Walker (born 1957) is an Australian writer, best known for his works on popular music but with a broader interest in social and cultural history and
theory.

 Sydney's "Sun-Herald" has called him "our best chronicler of Australian grass-roots culture."

 He has always been ahead of the curve.

 As "Rhythms" magazine said in 2015, "Like many of Walker’s projects, "Buried Country" was at least a decade ahead of its time," and as such he is remarkable as
a critic who has exerted a pro-active impact on Australian music and its development; groundbreaking books like "Inner City Sound" (1981) and "Buried Country"
(2000) especially have informed and inspired successive generations of musicians.

 Similarly, while he found best-selling success as Bon Scott's biographer, Walker's non-music books like "Football Life" (1998) and "Golden Miles" (2005) have
innovatively offered an appreciation of subjects hitherto hardly deemed worthy of serious consideration.
</item 16>

<item 17>
Buried Country
Buried Country is a highly regarded documentary film, book and soundtrack album and now also a stageshow as well.

 It is a prosopography, created by noted writer Clinton Walker, that tells the story of Australian country music in the Aboriginal community by focussing on the
genre's most important stars.
</item 17>

<item 18>
South of the Border (2009 film)
South of the Border is a 2009 American documentary film directed by Oliver Stone.

 The documentary premiered at the 2009 Venice Film Festival.

 Writer for the project Tariq Ali calls the documentary "a political road movie".

 Stone stated that he hopes the film will help people better understand a leader who is wrongly ridiculed "as a strongman, as a buffoon, as a clown."
</item 18>

<item 19>
Plain Clothes Theatre Productions
Plain Clothes Theatre Productions is a Bristol-based theatre company producing contemporary plays from around the globe.

 Formed in 2003 by artistic director Sam Berger, the company has produced work in London, Bristol, Cheltenham, Toronto and Vancouver.

 Their work has included plays by Joe Orton, Laura Wade and David Mamet, and their style is based around the teachings of American acting coach Sanford Meisner.
</item 19>

<item 20>
Cinema of Uruguay
The cinema of Uruguay has a role in the culture of Uruguay and is a part of Latin American cinema.

 Since the late 1990s, the Uruguayan cinema undergoes a process of evolution, during which its films have received positive reviews and been internationally
recognized.

 Over 120 films, fictions and non-fictions, have been produced since then.
</item 20>
=== END ITEM id=c015f328e5756b1a ===

=== ITEM id=bce957164d3070c7 ===
Gold sentences and facts:
Sentence 0: Your Lie in April Cover of the first tankōbon volume featuring Kōsei Arima and Kaori Miyazono 四 月 は 君 の 嘘 ( Shigatsu wa Kimi no Uso ) Manga Written by Naoshi Arakawa Published by Kodansha English publisher Kodansha Comics Demographic Shōnen Magazine Monthly Shōnen Magazine Original run April 6 , 2011 -- February 6 , 2015 Volumes 11 ( List of volumes ) Anime television series Directed by Kyōhei Ishiguro Written by Takao Yoshioka Music by Masaru Yokoyama Studio A-1 Pictures Licensed by Madman Entertainment Aniplex of America Anime Limited Original network Fuji TV ( Noitamina ) Original run October 9 , 2014 -- March 19 , 2015 Episodes 22 ( List of episodes ) Light novel Your Lie in April - A Six Person Etude Written by Yui Tokiumi Published by Kodansha English publisher Vertical Published November 17 , 2014 Volumes Manga Shigatsu wa Kimi no Uso : Coda Written by Naoshi Arakawa Demographic Shōnen Original run February 25 , 2015 -- October 28 , 2015 Volumes Original video animation Moments Directed by Kazuya Iwata Written by Takao Yoshioka Music by Masaru Yokoyama Studio A-1 Pictures Released May 15 , 2015 Runtime 23 minutes Live - action film Your Lie in April ( film ) Anime and Manga portal
  Fact 0.0: The cover shows the first tankōbon volume featuring Kōsei Arima and Kaori Miyazono.
  Fact 0.1: The title is 四 月 は 君 の 嘘 (Shigatsu wa Kimi no Uso).
  Fact 0.2: The manga Shigatsu wa Kimi no Uso is written by Naoshi Arakawa.
  Fact 0.3: The manga is published by Kodansha, with English publisher Kodansha Comics.
  Fact 0.4: The manga has the Shōnen demographic and was serialized in Monthly Shōnen Magazine.
  Fact 0.5: The manga's original run was April 6, 2011 to February 6, 2015.
  Fact 0.6: The manga has 11 volumes.
  Fact 0.7: The anime television series is directed by Kyōhei Ishiguro.
  Fact 0.8: The anime television series is written by Takao Yoshioka.
  Fact 0.9: The anime television series has music by Masaru Yokoyama.
  Fact 0.10: The anime television series is by studio A-1 Pictures.
  Fact 0.11: The anime is licensed by Madman Entertainment and Aniplex of America Anime Limited.
  Fact 0.12: The anime's original network is Fuji TV (Noitamina).
  Fact 0.13: The anime's original run was October 9, 2014 to March 19, 2015.
  Fact 0.14: The anime has 22 episodes.
  Fact 0.15: The light novel Your Lie in April - A Six Person Etude is written by Yui Tokiumi.
  Fact 0.16: The light novel is published by Kodansha, with English publisher Vertical.
  Fact 0.17: The light novel was published November 17, 2014.
  Fact 0.18: The manga Shigatsu wa Kimi no Uso: Coda is written by Naoshi Arakawa.
  Fact 0.19: The manga Shigatsu wa Kimi no Uso: Coda has the Shōnen demographic.
  Fact 0.20: The manga Shigatsu wa Kimi no Uso: Coda's original run was February 25, 2015 to October 28, 2015.
  Fact 0.21: The original video animation Moments is directed by Kazuya Iwata.
  Fact 0.22: The original video animation Moments is written by Takao Yoshioka.
  Fact 0.23: The original video animation Moments has music by Masaru Yokoyama.
  Fact 0.24: The original video animation Moments is by studio A-1 Pictures.
  Fact 0.25: The original video animation Moments was released May 15, 2015.
  Fact 0.26: The original video animation Moments has a runtime of 23 minutes.
  Fact 0.27: There is a live-action film titled Your Lie in April.

Retrieved items:
<item 1>
Your Lie in April
The adaptation , slated to be released in Japan in September 2016 , will be written by Strawberry Night 's live - action scriptwriter Yukari Tatsui , and
directed by Paradise Kiss 's live - action director Takehiko Shinjō . Stage play ( edit ) In the May issue of Monthly Shōnen Magazine , it was announced that a
stage play adaptation of the manga was green - lit , and set to run on August the same year . The stage play was announced to be held at the AiiA 2.5 Theater
Tokyo from August 24 , 2017 to September 3 , 2017 , and at the Umeda Arts Theater in Osaka from September 7 , 2017 to September 10 , 2017 . The stage play is
directed by Naohiro Ise , and written by Kaori Miura . It was also revealed that the play would have live musical performances , with Yuta Matsumura performing
the piano , and Shuko Kobayashi performing the violin .
</item 1>

<item 2>
Your Lie in April
An anime television series adaptation by A-1 Pictures aired from October 2014 to March 2015 on Fuji TV 's Noitamina block . A live - action film adaptation of
the same name was released in September 2016 . Contents ( hide ) 1 Plot 2 Characters 3 Media 3.1 Manga 3.1. 1 Volume list 3.2 Anime 3.3 Live - action film 3.4
Stage play 4 Reception 5 References 6 External links Plot ( edit ) Piano prodigy Kōsei Arima dominated various music competitions and has become famous among
child musicians , but also controversial . After the death of his abusive mother , who was also his coldhearted instructor who forced him to play the piano
emotionlessly , he had a mental breakdown at the age of eleven while performing at a piano recital which resulted in him no longer being able to hear the sound
of his piano even though his hearing was perfectly fine .
</item 2>

<item 3>
Your Lie in April
It premiered on October 10 , 2014 in Japan and ended on March 20 , 2015 . The first opening theme song is `` Hikaru Nara '' ( 光る なら , lit . If You Will Shine )
by Goose house and the first ending theme song is `` Kirameki '' ( キラメキ , lit . Sparkle ) by wacci . The second opening song is `` Nanairo Symphony '' ( 七色
シンフォニー , Nanairo Shinfonī , lit . `` Seven Colored Symphony '' ) by Coalamode and the second ending theme is `` Orange '' ( オレンジ , Orenji ) by 7 ! ! ( Seven
Oops ) . The original soundtracks are composed by Masaru Yokoyama . In North America , Aniplex of America licensed the series within the region , who
simulcasted the series on Crunchyroll , Aniplex Channel , Hulu and Viewster . In Australia and New Zealand , the series is licensed by Madman Entertainment ,
who streamed the series on AnimeLab .
</item 3>

<item 4>
Your Lie in April
Retrieved 24 March 2016 . External links ( edit ) Your Lie in April at Kodansha Anime official website Your Lie in April ( manga ) at Anime News Network 's
encyclopedia Kodansha Manga Award -- Shōnen 1970s Black Jack and The Three - Eyed One by Ozamu Tezuka ( 1977 ) Football Hawk by Noboru Kawasaki ( 1978 ) Tonda
Couple by Kimio Yanagisawa ( 1979 ) 1980s Susano Oh by Gō Nagai ( 1980 ) Sanshirō of 1 , 2 by Makoto Kobayashi ( 1981 ) Gakuto Retsuden by Motoka Murakami (
1982 ) The Kabocha Wine by Mitsuru Miura ( 1983 ) Bats & Terry by Yasuichi Ōshima ( 1984 ) Bari Bari Densetsu by Shuichi Shigeno ( 1985 ) Kōtarō Makaritōru !
</item 4>

<item 5>
Your Lie in April
The letter states that she was in love with Kōsei the whole time , and that her supposed feelings towards Watari were fabricated in order to get closer to Kōsei
without emotionally injuring Tsubaki , who also has limerent feelings towards Kōsei . Although at first consumed with grief , Kōsei finds comfort in Tsubaki ,
who promises not to abandon him . Characters ( edit ) Kōsei Arima ( 有馬 公 生 , Arima Kōsei ) Voiced by : Natsuki Hanae ( Japanese ) ; Max Mittelman ( English ) &
Piano performance by : Tomoki Sakata Played by : Kento Yamazaki ( live - action film ) ; Shintarō Anzai ( stage play ) Kōsei is a former child prodigy in
playing piano , dubbed the `` Human Metronome '' for his near - inhuman mechanical accuracy , a product of his mother 's overly strict methods of teaching . His
ability to play the piano with unparalleled precision led him to win many competitions across Japan and even be invited to play abroad .
</item 5>

<item 6>
Your Lie in April
wikipedia.org/w/index.php?title=Your_Lie_in_April&oldid=838327454 '' Categories : Manga series 2011 manga 2014 anime television series 2015 manga 2015 anime
OVAs 2015 comics endings 2015 Japanese television series endings A-1 Pictures Comedy - drama anime and manga Kodansha manga Madman Entertainment anime Manga
adapted into films Music - themed anime and manga NoitaminA Romance anime and manga School anime and manga Shōnen manga Slice of life anime and manga Tragedy
anime and manga Works about pianos and pianists Winner of Kodansha Manga Award ( Shōnen ) Hidden categories : CS1 Japanese - language sources ( ja ) Articles
containing Japanese - language text Official website different in Wikidata and Wikipedia Talk Contents About Wikipedia Azərbaycanca Català Español Français 한국어
Bahasa Indonesia Italiano Nederlands 日本 語 Norsk Português Română Русский Simple English Suomi Tagalog ไทย Tiếng Việt 中文 11 more Edit links This page was last
edited on 26 April 2018 , at 09 : 28 .
</item 6>

<item 7>
Your Lie in April
Nē , Mama Kī Te Yo ) 5 January 17 , 2013 ISBN 978 - 4 - 06 - 371359 - 6 December 29 , 2015 ISBN 978 - 1 - 63 - 236175 - 2 `` Falling '' ( 墜ちる , Ochiru ) `` The
Scenery When I 'm with You '' ( 君 と いた 景色 , Kimi Toita Keshiki ) `` Along the Railroad Track '' ( 線路 沿い の 道 , Senro - zoi no Michi ) `` Under the Bridge '' ( 橋
の 下 , Hashi no Shita ) 6 May 17 , 2013 ISBN 978 - 4 - 06 - 371375 - 6 March 29 , 2016 ISBN 978 - 1 - 63 - 236176 - 9 `` Candied Apple '' ( りんご 飴 , Ringo Ame )
`` Twinkle , Twinkle , Little Star '' ( トゥインク ル リトル スタ ,
</item 7>

<item 8>
*Your Lie in April* (*Shigatsu wa Kimi no Uso*) is Naoshi Arakawa’s 11-volume shōnen manga, serialized in Kodansha’s *Monthly Shōnen Magazine* from 2011 to
2015. Piano prodigy Kōsei Arima loses the ability to hear his playing after his abusive mother’s death and a recital breakdown. Violinist Kaori Miyazono helps
him reconnect with music. A 22-episode
</item 8>

<item 9>
Your Lie in April
at 09 : 28 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
Your Lie in April
Kōsei has n't touched in four years ( he was fifteen in the series ) the piano , and views the world in monochrome , without any flair or color , resigning
himself to living out his life with his childhood friends , Tsubaki and Watari , until , one day , a girl changes everything . Kaori Miyazono , an audacious ,
free - spirited , fourteen - year - old violinist whose playing style reflects her manic personality , helps Kōsei return to the music world and shows that it
should be free and mold - breaking unlike the structured and rigid style Kōsei was used to , and as she continues to uplift him , he quickly realizes that he
loves her , though she already likes Watari . However , while performing together ( Kōsei having been dragged into it by Kaori ) , Kaori suddenly collapses
after a moving performance and is hospitalised . At first Kaori says that she is anaemic and just needs some routine testing , but this is revealed to be a lie
when flashes of her past reveal her collapsing and bleeding many times before .
</item 10>

<item 11>
Your Lie in April
Kaori Miyazono ( 宮園 かをり , Miyazono Kawori ) Voiced by : Risa Taneda ( Japanese ) ; Erica Lindbeck ( English ) & Violin performance by : Yūna Shinohara Played by
: Suzu Hirose ( live - action film ) ; Arisa Matsunaga ( stage play ) Kaori is Tsubaki 's classmate ; she is a free - spirited violinist who has drawn much
criticism from judging panels due to her unwillingness to adhere strictly to the score , but is highly favored by audiences that hear her playing . Kaori first
met Kōsei when she asked Tsubaki to set her up with Watari . As their friendship grew , she eventually convinced Kōsei to play the piano again , first as her
accompanist and later in a piano competition . It is revealed at the end of the anime , in a letter addressed to Kōsei , that she had asked to be set up with
Watari in order to meet Kōsei , knowing that Watari and Tsubaki were good friends of his .
</item 11>

<item 12>
Your Lie in April
Your Lie in April - Wikipedia Your Lie in April Jump to : navigation , search This article is about the manga and anime . For the live - action film adaptation
, see Your Lie in April ( film ) . Your Lie in April Cover of the first tankōbon volume featuring Kōsei Arima and Kaori Miyazono 四 月 は 君 の 嘘 ( Shigatsu wa Kimi
no Uso ) Manga Written by Naoshi Arakawa Published by Kodansha English publisher Kodansha Comics Demographic Shōnen Magazine Monthly Shōnen Magazine Original
run April 6 , 2011 -- February 6 , 2015 Volumes 11 ( List of volumes ) Anime television series Directed by Kyōhei Ishiguro Written by Takao Yoshioka Music by
Masaru Yokoyama Studio A-1 Pictures Licensed by Madman Entertainment Aniplex of America Anime Limited Original network Fuji TV ( Noitamina ) Original run
October 9 , 2014 -- March 19 ,
</item 12>

<item 13>
Your Lie in April
The series is licensed in the United Kingdom and Ireland by Anime Limited . The series was later made available on Netflix with the English dub , as well as
English subtitles . Live - action film ( edit ) Main article : Your Lie in April ( film ) On August 24 , 2015 , the domain ' kimiuso-movie.jp ' was registered
under Toho , a Japanese film production and distribution company , which made fans believe that a movie adaptation was in the works . Speculations were
confirmed in September 2015 when the main cast was announced for the live - action adaptation of the series : Kento Yamazaki as Kōsei Arima , Suzu Hirose as
Kaori Miyazono , E-girls ' Anna Ishii as Tsubaki Sawabe , and Taishi Nakagawa as Ryōta Watari . While the original story depicts the characters in their junior
high year , it is announced that they will be in their second - year of high school in the film .
</item 13>

<item 14>
Your Lie in April
Media ( edit ) Manga ( edit ) The Your Lie in April manga series is written and illustrated by Naoshi Arakawa , and began serialization on April 6 , 2011 in
Kodansha 's Monthly Shōnen Magazine . The first tankōbon was published by Kodansha on September 16 , 2011 , and the final volume was released in two editions ,
a regular edition and a limited edition , with the limited edition bundled with an OVA , and was released on May 15 , 2015 . The series is licensed in English
in North America by Kodansha Comics , and the first volume was published on April 21 , 2015 . A spin - off manga titled Shigatsu wa Kimi no Uso : Coda was
bundled with the release of the Blu - ray release of the anime series . It was later published in tankōbon format on August 17 , 2016 . Volume list ( edit ) No
. Japanese release date Japanese ISBN English release date English ISBN September 16 , 2011 ISBN 978 - 4 - 06 - 371301 - 5 April 21 ,
</item 14>

<item 15>
Your Lie in April
. KODANSHA COMICS . Retrieved February 23 , 2015 . Jump up ^ `` Vertical to Release Your Lie in April Light Novel in July '' . Anime News Network . May 22 ,
2017 . Retrieved May 23 , 2017 . Jump up ^ `` Shōsetsu Shigatsu wa Kimi no Uso - 6 - nin no Etude '' 小説 四 月 は 君 の 嘘 6 人 の エチュード . Kodansha . Retrieved May 23 ,
2017 . Jump up ^ `` Shigatsu wa Kimi no Uso Manga Gets Noitamina Anime '' . Anime News Network . March 21 , 2014 . Retrieved March 21 , 2014 . ^ Jump up to : ``
Live - Action Your Lie in April Film Opens in September '' . Anime News Network . Retrieved 29 January 2016 .
</item 15>

<item 16>
Your Lie in April
The main cast was announced , and stars : Shintarō Anzai as Kōsei Arima , Arisa Matsunaga as Kaori Miyazono , Misato Kawauchi as Tsubaki Sawabe , Masanari Wada
as Ryōta Watari , Haruka Yamashita as Emi Igawa , and Shōjirō Yokoi as Takeshi Aiza . Additional cast was later announced , with : Takako Nakamura as Yuriko
Ochiai , Shun Mikami as Akira Takayanagi , Haruka Igarashi as Nao Kashiwagi , Kuniko Kodama as Hiroko Seto , and Ryōko Tanaka as Saki Arima . Reception ( edit )
The manga won the award for Best Shōnen Manga at the 37th Kodansha Manga Awards . It was nominated for the 5th Manga Taishō . The anime adaptation was the
winner of the Yomiuri Shimbun newspaper 's 2016 Sugoi Japan Awards . References ( edit ) Jump up ^ `` Kodansha Comics has licensed Your Lie in April ! '' .
</item 16>

<item 17>
Your Lie in April
Little Star '' ( トゥインク ル リトル スタ , Tuinkuru Ritoru Sta ) `` Spurred to Action '' ( つき 動かす , Tsuki Ugokasu ) `` Rays of Light '' ( 射す 光 , Sasu Hikari ) 7
September 17 , 2013 ISBN 978 - 4 - 06 - 371387 - 9 April 26 , 2016 ISBN 978 - 1 - 63 - 236177 - 6 `` Connection '' ( つながる , Tsunagaru ) `` A Chain '' ( 連鎖 ,
Rensa ) `` Superimposed Outlines '' ( 車 なる 輪郭 , Kurumanaru Rinkaku ) `` Footprints '' ( 足跡 , Ashiato ) 8 January 17 , 2014 ISBN 978 - 4 - 06 - 371405 - 0 July 5
, 2016 ISBN 978 - 1 - 63 - 236178 - 3 `` Liar '' ( うそつき ,
</item 17>

<item 18>
Your Lie in April
2016 ISBN 978 - 1 - 63 - 236180 - 6 `` A Promise '' ( 約束 , Yakusoku ) `` Goodbye , Hero '' ( さよなら ヒーロー , Sayonara Hīrō ) `` Caught in the Rain '' ( 雨 やどり ,
Amayadori ) `` Hand in Hand '' ( 手 と 手 , Te to Te ) 11 May 15 , 2015 ISBN 978 - 4 - 06 - 371467 - 8 ISBN 978 - 4 - 06 - 358752 - 4 ( limited edition ) December
27 , 2016 ISBN 978 - 1 - 63 - 236312 - 1 `` Snow '' ( 雪 , Yuki ) `` Again '' ( アゲイン , Agein ) `` Ballade '' ( バラード , Barādo ) `` Spring Breeze '' ( 春風 ,
Harukaze ) Anime ( edit ) See also : List of Your Lie in April episodes A-1 Pictures has aired the anime production of Your Lie in April .
</item 18>

<item 19>
Your Lie in April
2014 -- March 19 , 2015 Episodes 22 ( List of episodes ) Light novel Your Lie in April - A Six Person Etude Written by Yui Tokiumi Published by Kodansha English
publisher Vertical Published November 17 , 2014 Volumes Manga Shigatsu wa Kimi no Uso : Coda Written by Naoshi Arakawa Demographic Shōnen Original run February
25 , 2015 -- October 28 , 2015 Volumes Original video animation Moments Directed by Kazuya Iwata Written by Takao Yoshioka Music by Masaru Yokoyama Studio A-1
Pictures Released May 15 , 2015 Runtime 23 minutes Live - action film Your Lie in April ( film ) Anime and Manga portal Your Lie in April , known in Japan as
Shigatsu wa Kimi no Uso ( 四 月 は 君 の 嘘 ) or just simply Kimiuso , is a Japanese manga series written and illustrated by Naoshi Arakawa . The series was
serialized in Kodansha 's Monthly Shōnen Magazine from April 2011 to May 2015 .
</item 19>

<item 20>
Your Lie in April
Kodansha . Retrieved January 27 , 2016 . Jump up ^ `` Your Lie in April 9 '' . Penguin Random House . Retrieved April 11 , 2016 . Jump up ^ 四 月 は 君 の 嘘 ( 10 ) (
Your Lie in April ( 10 ) ) ( in Japanese ) . Kodansha . Retrieved January 27 , 2016 . Jump up ^ `` Your Lie in April 10 '' . Penguin Random House . Retrieved
November 6 , 2016 . Jump up ^ `` Your Lie in April 11 '' . Penguin Random House . Retrieved April 11 , 2016 . Jump up ^ `` Goose House to Perform Opening ,
Cover Songs for Shigatsu wa Kimi no Uso Anime '' . Anime News Network . August 15 , 2014 . Retrieved August 3 , 2017 . Jump up ^ `` Coala Mode , 7 ! ! Perform
Theme Songs For Your Lie in April Anime 's 2nd Half '' . Anime News Network .
</item 20>
=== END ITEM id=bce957164d3070c7 ===

=== ITEM id=957d95128a098000 ===
Gold sentences and facts:
Sentence 0:  It flows in a west to east direction from the western part of the state in the Everglades past the Miami International Airport to a salinity control center near the Miami River.
  Fact 0.0: It flows in a west to east direction.
  Fact 0.1: It flows from the western part of the state in the Everglades.
  Fact 0.2: It flows past the Miami International Airport.
  Fact 0.3: It flows to a salinity control center near the Miami River.
Sentence 1: The Genesee River is a tributary of Lake Ontario flowing northward through the Twin Tiers of Pennsylvania and New York in the United States.
  Fact 1.0: The Genesee River is a tributary of Lake Ontario.
  Fact 1.1: The Genesee River flows northward.
  Fact 1.2: The Genesee River flows through the Twin Tiers of Pennsylvania.
  Fact 1.3: The Genesee River flows through the Twin Tiers of New York in the United States.

Retrieved items:
<item 1>
Beaver and Erie Canal
The Beaver and Erie Canal, also known as the Erie Extension Canal, was part of the Pennsylvania Canal system and consisted of three sections: the Beaver
Division, the Shenango Division, and the Conneaut Division.

 The canal ran 136 mi north–south near the western edge of the state from the Ohio River to Lake Erie through Beaver County, Lawrence County, Mercer County,
Crawford County, and Erie County, Pennsylvania.
</item 1>

<item 2>
Broad Street Bridge (Rochester, New York)
Erie Canal: Second Genesee Aqueduct, also known as the Broad Street Aqueduct or Broad Street Bridge, is a historic stone aqueduct located at Rochester in Monroe
County, New York.

 It was constructed in 1836-1842 and originally carried the Erie Canal over the Genesee River.

 The overall length of the aqueduct including the wings and abutments is 800 ft .

 The aqueduct is 70 ft wide and has massive parapets on either side.

 It is one of four major aqueducts in the mid-19th century Erie Canal system.

 In 1927, a roadbed was added to carry automobile traffic and named Broad Street.

 It also carried a part of the Rochester Subway.
</item 2>

<item 3>
New York State Canal System
The New York State Canal System (formerly known as the New York State Barge Canal) is a successor to the Erie Canal and other canals within New York.

 Currently, the 525 mi system is composed of the Erie Canal, the Oswego Canal, the Cayuga–Seneca Canal, and the Champlain Canal.

 In 2014 the system was listed as a national historic district on the National Register of Historic Places in its entirety, and in 2016 it was designated a
National Historic Landmark.
</item 3>

<item 4>
The entries cover historic U.S. canals, waterways, water systems, and sites. Transport canals include Beaver–Erie (136 miles), Delaware (60), Whitewater (76),
and Susquehanna–Tidewater (43), plus interstate and regional routes; many declined with railroad competition. The Dismal Swamp Canal, opened in 1805 and closed
in 2016, served the Intracoastal Waterway; nearby park and refuge protect the swamp.
</item 4>

<item 5>
Genesee Valley Park
Genesee Valley Park is located in the south side of Rochester, New York along the shores of the Genesee River.

 The New York State Barge Canal (the currently in-use portion of the Erie Canal) crosses the Genesee River within the park.

 The University of Rochester is located near the park's north entrance.
</item 5>

<item 6>
Erie Canal Lock 52 Complex
Erie Canal Lock 52 Complex is a national historic district located at Port Byron and Mentz in Cayuga County, New York.

 The district includes two contributing buildings (the Erie House and the blacksmith shop / mule barn); three contributing engineering structures (Erie Canal
Lock 52, culvert, and canal prism of the enlarged Erie Canal); and archaeological sites associated with the canal operations.

 Lock 52 was constructed 1849-1853 as part of the Enlarged Erie Canal program.

 It remained in operation until the rerouting of the canal under the New York State Barge Canal System in 1917.

 The Erie House was built in 1894 and is a two story frame structure that housed a saloon and hotel.
</item 6>

<item 7>
Tamiami Canal
The Tamiami Canal or C-4 Canal, is a canal located in southern Florida in the United States.

 It flows in a west to east direction from the western part of the state in the Everglades past the Miami International Airport to a salinity control center
near the Miami River.

 It averages 8 ft in depth and is over 100 ft wide in some areas.
</item 7>

<item 8>
Lowell Power Canal System and Pawtucket Gatehouse
The Lowell Power Canal System is the largest power canal system in the United States, at 5.6 miles in length.

 The system's estimated output is 10,000 horsepower, operating six major canals on two levels, controlled by numerous gates.

 The system was begun in the 1790s, beginning its life as a transportation canal called the Pawtucket Canal, which was constructed to get logs from New
Hampshire down the Merrimack River to shipbuilding centers at Newburyport, Massachusetts, bypassing the 30-plus-foot drop of the Pawtucket Falls.
</item 8>

<item 9>
Whitewater River (Great Miami River)
The Whitewater River is a 101 mi southerly flowing right tributary of the Great Miami River in southeastern Indiana and southwestern Ohio in the United States.

 It is formed by the confluence of two forks, the West Fork and East Fork.

 The name is a misnomer, as there is no true white water on the river.

 However, there are many rapids due to the steep gradient present - the river falls an average of 6 ft/mile .

 The gradient rendered upstream navigation impossible, and in the mid-nineteenth century resulted in the construction of the Whitewater Canal paralleling the
river from north of Connersville, Indiana, to the Ohio River.
</item 9>

<item 10>
Black Creek (Genesee River)
Black Creek is a tributary of the Genesee River that runs for 46 mi in western New York, United States.

 The creek begins in Middlebury in Wyoming County and runs north for roughly the first half of its course and east for the other half, eventually joining the
Genesee River in Chili, Monroe County.

 Its drainage area spans around 202 mi2 , which is largely rural and agricultural.

 As of 2000, 40,000 residents lived in the creek's drainage area.
</item 10>

<item 11>
Genesee River
The Genesee River is a tributary of Lake Ontario flowing northward through the Twin Tiers of Pennsylvania and New York in the United States.
</item 11>

<item 12>
Edison Sault Power Canal
The Edison Sault Power Canal supplies the Saint Marys Falls Hydropower Plant, a Cloverland Electric Cooperative hydroelectric plant, in Sault Ste. Marie,
Michigan.

 Excavation of the power canal began in September 1898 and was completed in June 1902.

 The canal and hydroelectric complex were named a Historic Civil Engineering Landmark in 1983.
</item 12>

<item 13>
Seneca River Crossing Canals Historic District
Seneca River Crossing Canals Historic District is a national historic district located at Montezuma and Tyre in Cayuga and Seneca Counties, New York.

 The district includes more than a mile of the Enlarged Erie Canal prism (built here between 1849 and 1857); towpath and heelpath; a drydock; the remains of the
Richmond (Montezuma) Aqueduct crossing the Seneca River; remnants of the original Erie Canal, built between 1817 and 1825 and including Lock #62 and piers of
the original mule bridge from that era; and a culvert that carries a stream beneath the Enlarged Erie Canal.
</item 13>

<item 14>
Dismal Swamp Canal
The Dismal Swamp Canal is located along the eastern edge of the Great Dismal Swamp in Virginia and North Carolina in the United States.

 It is the oldest continually operating man-made canal in the United States, opened in 1805, and closed in October 2016.

 It is part of the Intracoastal Waterway, an inland route, which parallels the east coast and offers boaters shelter from the Atlantic Ocean from Manasquan
Inlet, New Jersey, to Brownsville, Texas.

 The route runs through bays, lakes, rivers, streams, and canals, and includes the Intracoastal Waterway running from Norfolk, Virginia, to the Florida Keys.
</item 14>

<item 15>
Cayuga–Seneca Canal
The Cayuga–Seneca Canal is a canal in New York, United States.

 It is now part of the New York State Canal System.
</item 15>

<item 16>
Oatka Creek
Oatka Creek ( ) is the third longest tributary of the Genesee River, located entirely in the Western New York region of the U.S. state of New York.

 From southern Wyoming County, it flows 58 mi to the Genesee near Scottsville, draining an area of 215 sqmi that includes all or part of 23 towns and villages
in Wyoming, Genesee, Livingston and Monroe counties as well.

 Its name means "leaving the highlands" or "approaching an opening" in Seneca.
</item 16>

<item 17>
New York State Canal Corporation
The New York State Canal Corporation is responsible for the oversight, administration and maintenance of the New York State Canal System, which consists of the
Erie Canal, Cayuga–Seneca Canal, Oswego Canal and Champlain Canal.

 It is also involved with the development and maintenance of the New York State Canalway Trail and with the general development and promotion of the Erie Canal
Corridor as both a tourist attraction and a working waterway.
</item 17>

<item 18>
Flagami
The Flagami is a neighborhood in Miami, Florida, United States, roughly defined as south and east of the Tamiami Canal, north of the Tamiami Trail (US 41/South
Eighth Street), and west of Red Road (SR 959/West 57th Avenue), bisected by Flagler Street.
</item 18>

<item 19>
Brunswick–Altamaha canal
The Brunswick–Altamaha Canal was a 12-mile-long canal built to connect the Altamaha River to the city of Brunswick, Georgia at the Turtle River to transport
goods from Brunswick's port to areas farther north and inland.

 It included locks on both ends of the canal.

 The canal was originally proposed in 1798 and after two failed charters (1826 and 1830), construction was started in 1836 by Thomas Butler King.

 The project was estimated to cost $450,000.

 The canal was finished and opened in 1854; however, by that time the canal was obsolete because of new railroads.

 The canal was closed by 1860.

 The Columbian mammoth was discovered during the construction of the canal.
</item 19>

<item 20>
New York’s Erie Canal heritage includes Lock 52 (1849–53), canal buildings and archaeological sites; the 1836–42 Broad Street Aqueduct later became a road and
subway route. The 1905 song “Low Bridge” recalls mule-powered canal traffic. The 525-mile state canal system includes the Erie, Oswego, Cayuga–Seneca and
Champlain canals. The Genesee River and tributaries Black Creek and Oatka Creek drain western New
</item 20>
=== END ITEM id=957d95128a098000 ===
