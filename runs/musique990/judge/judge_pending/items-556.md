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

=== ITEM id=f3912bd7e35533c2 ===
Gold sentences and facts:
Sentence 0: Dolores Claiborne is a 1995 American psychological thriller drama film directed by Taylor Hackford and starring Kathy Bates, Jennifer Jason Leigh, and David Strathairn. It is based on the novel of the same name by Stephen King. The plot focuses on the strained relationship between a mother and her daughter, largely told through flashbacks, after her daughter arrives to her remote hometown on a Maine island where her mother has been accused of murdering the elderly woman for whom she cared.
  Fact 0.0: Dolores Claiborne is a 1995 American psychological thriller drama film.
  Fact 0.1: Dolores Claiborne was directed by Taylor Hackford.
  Fact 0.2: Dolores Claiborne stars Kathy Bates.
  Fact 0.3: Dolores Claiborne stars Jennifer Jason Leigh.
  Fact 0.4: Dolores Claiborne stars David Strathairn.
  Fact 0.5: Dolores Claiborne is based on the novel of the same name by Stephen King.
  Fact 0.6: The plot of Dolores Claiborne focuses on the strained relationship between a mother and her daughter.
  Fact 0.7: The plot of Dolores Claiborne is largely told through flashbacks.
  Fact 0.8: The daughter arrives at the mother's remote hometown on a Maine island.
  Fact 0.9: The mother in Dolores Claiborne has been accused of murdering the elderly woman for whom she cared.
Sentence 1: Love Ranch is a 2010 American drama film directed by Taylor Hackford and starring Helen Mirren, Joe Pesci, Sergio Peris-Mencheta, Gina Gershon and Bryan Cranston. It was written by .
  Fact 1.0: Love Ranch is a 2010 American drama film.
  Fact 1.1: Love Ranch was directed by Taylor Hackford.
  Fact 1.2: Love Ranch stars Helen Mirren.
  Fact 1.3: Love Ranch stars Joe Pesci.
  Fact 1.4: Love Ranch stars Sergio Peris-Mencheta.
  Fact 1.5: Love Ranch stars Gina Gershon.
  Fact 1.6: Love Ranch stars Bryan Cranston.
  Fact 1.7: The text gives no writer for Love Ranch.

Retrieved items:
<item 1>
Marnie (film)
Margaret ``Marnie ''Edgar (Tippi Hedren) steals $10,000 from her employer's company safe and flees. She had used her charms on Sidney Strutt (Martin Gabel), a
tax consultant, to get a clerical job without references. After changing her appearance and identity, she makes a quick trip to a horse stable in Virginia,
where she keeps a horse named Forio, and then to Baltimore for a surprise visit to her mother, Bernice (Louise Latham). Though Bernice seems to care more for a
young neighbor named Jessie than she does for her own daughter, Marnie gives her money.
</item 1>

<item 2>
Callie Torres
Callie and Arizona have a five - year relationship, ultimately marrying in the seventh season and divorcing in the eleventh season. Callie starts a new
relationship with Penny Blake and leaves to go to New York with her in the twelfth - season finale. Shonda Rhimes spoke on Ramirez's abrupt departure, saying,
``This one was different because it was n't a big planned thing. I had a different plan going and when Sara came in and said, 'I really need to take this
break,' I was lucky that we'd shot the end of the season with her going to New York. ''
</item 2>

<item 3>
Oscar Saul
Oscar Saul (December 26, 1912, New York City – May 23, 1994, Los Angeles) was an American writer. Saul wrote or collaborated on the screenplays for numerous
movies from the 1940s through to the early 1980s. His best-known work was on the screen adaptation of Tennessee Williams' "A Streetcar Named Desire".
</item 3>

<item 4>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 4>

<item 5>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 5>

<item 6>
Linda Evans
Linda Evans (born Linda Evenstad on November 18, 1942), is an American actress known primarily for her roles on television. In the 1960s, she gained notice for
playing Audra Barkley, the daughter of Victoria Barkley (played by Barbara Stanwyck) in the Western television series, The Big Valley (1965 -- 1969). However,
she is most prominently known for the role of Krystle Carrington, the devoted wife of Blake Carrington (played by John Forsythe) in the 1980s ABC prime time
soap opera Dynasty, a role she played from 1981 to 1989.
</item 6>

<item 7>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 7>

<item 8>
Lois Lane (Smallville)
Lois Lane is a fictional character on the television series Smallville; she was portrayed continually by Erica Durance since her first appearance in the season
four premier ``Crusade ''to the series finale. Durance began as a guest star in season four but was promoted to series regular status beginning in season five.
The character of Lois Lane, first created for comic books by Jerry Siegel and Joe Shuster in 1938 to be the love interest for Clark Kent and his alter - ego
Superman, was adapted to television in 2001 by Alfred Gough and Miles Millar -- this is the fourth time the character has been adapted into a live - action
television series.
</item 8>

<item 9>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 9>

<item 10>
List of American Horror Story: Roanoke characters
He offers to bring Lee to her daughter, but only for $25,000, causing an enraged Matt evicts him from their property, accusing him of being a fraud. In an
attempt to prove he is n't, he displays knowledge of Lee's oldest daughter, Emily. Lee continues to seek his services, and has him negotiate the return of
Flora. He makes a deal with the Butcher that Flora will be returned if they move out of the house. While taking an Uber back to his hotel, he sees Flora run
across the road. He abandons the Uber and pursues her in the woods, but is captured by the Butcher and her acolytes, and is killed and disemboweled for their
first sacrifice.
</item 10>

<item 11>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 11>

<item 12>
Invisible Child
Invisible Child is a 1999 American television drama film starring Rita Wilson as a mother who imagines she has three children when she has only two. Fearing his
wife may be institutionalized because of her delusional disorder, her husband goes along with this charade as though it is perfectly normal. The 10-year-old
daughter assists her father in facilitating the delusion. The youngest child seems to really believe that he has a sister named "Maggie." They hire a nanny who
initially goes along with the family's unusual situation, but she becomes concerned about the effects on the real children and reports the family to child
protective services.
</item 12>

<item 13>
Love Ranch
Love Ranch is a 2010 American drama film directed by Taylor Hackford and starring Helen Mirren, Joe Pesci, Sergio Peris-Mencheta, Gina Gershon and Bryan
Cranston. It was written by .
</item 13>

<item 14>
Adam-12
The personal lives of Malloy and Reed come up on occasion, and are always tied into their duties. Malloy is a bachelor who has at least two girlfriends during
the course of the series (the last being Judy (Aneta Corsaut)), while Reed is married to a woman named Jean (played by several actresses including Kristin
Nelson) and later becomes a father.
</item 14>

<item 15>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 15>

<item 16>
Thelma & Louise
Thelma & Louise is a 1991 American road film produced by Ridley Scott and Mimi Polk Gitlin, directed by Scott and written by Callie Khouri. It stars Geena Davis
as Thelma and Susan Sarandon as Louise, two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael
Madsen, and Brad Pitt, whose career was launched by the film.
</item 16>

<item 17>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 17>

<item 18>
Pulse (1988 film)
Pulse is a 1988 American science-fiction horror film written and directed by Paul Golding, drawing influence from previous works of science fiction and horror,
and starring Cliff De Young, Roxanne Hart, Joseph Lawrence, and Matthew Lawrence. The film's title refers to a highly aggressive and intelligent pulse of
electricity that terrorizes the occupants of a suburban house in Los Angeles, California. The film was produced through Columbia Pictures and the Aspen Film
Society and distributed by Columbia Pictures. The titular Pulse and its accompanying elements were designed by Cinema Research.
</item 18>

<item 19>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 19>

<item 20>
Isabel Gillies
Isabel Gillies (born February 9, 1970 in New York City, New York) is an American author and former actress. She played Elliot Stabler's wife, Kathy, in Law &
Order: Special Victims Unit. Her memoir, ``Happens Every Day, ''was a New York Times bestseller, and her most recent book is the young adult novel Starry Night.
</item 20>

<item 21>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 21>

<item 22>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She is best known for portraying Olivia Castle in
Final Destination 5 and Steffy Forrester in The Bold and the Beautiful, the latter earning her two Daytime Emmy Award nominations in 2012 and 2013.
</item 22>

<item 23>
Claudia Wells
Claudia Grace Wells (born July 5, 1966) is an American actress best known for her role as Jennifer Parker in the film Back to the Future (1985).
</item 23>

<item 24>
Don Draper
Don Draper Mad Men character Jon Hamm as Don Draper First appearance ``Smoke Gets in Your Eyes ''(1.01) Last appearance`` Person to Person'' (7.14) Created by
Matthew Weiner Portrayed by Jon Hamm Brandon Killham (Young Dick Whitman) Information Full name Donald Francis Draper Nickname (s) Don, Dick Aliases Richard
Whitman (birth name) Occupation Senior Partner and Creative Director, Sterling Cooper & Partners (season 6 -- present; End of Season 7 Part 1 for Creative
Director) Founding Partner, Sterling Cooper Draper Pryce (seasons 4 -- 6) Creative Director, Sterling Cooper (seasons 1 -- 3) Family Archibald Whitman
Evangeline Abigail Whitman (stepmother) Uncle Mac (stepfather) Spouse (s) Megan Calvet (1965 -- 1970) Betty Hofstadt (1953 -- 1964) Anna M. Draper (widow of
real Don Draper, div. 1953) Children Sally Beth Draper (daughter) Robert ``Bobby ''Draper (son) Eugene Scott Draper (son) Relatives Adam Whitman (half brother)
</item 24>

<item 25>
Diana Bracho
Diana Bracho is the daughter of actor/director Julio Bracho, the niece of actress Andrea Palma and the aunt of actor Julio Bracho (named after his grandfather).
She married Dr. Felipe Bracho, a university professor. They have a daughter, Andrea. She married, secondly, to Rafael Cortes, an artist, designer and painter.
He died in March 2011.
</item 25>

<item 26>
Christel Khalil
Christel Khalil Christel Adnana Mina Khalil (1987 - 11 - 30) November 30, 1987 (age 30) Los Angeles, California Occupation Actress Years active 1993 -- present
Known for The Young and the Restless as Lily Winters (2002 -- present) Spouse (s) Stephen Hensley (m. 2008 -- 2011) Children
</item 26>

<item 27>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 27>

<item 28>
Father of the Bride (1950 film)
Father of the Bride is a 1950 American comedy film directed by Vincente Minnelli, about a man trying to cope with preparations for his daughter's upcoming
wedding. The movie stars Spencer Tracy in the titular role, Joan Bennett, Elizabeth Taylor, Don Taylor, Billie Burke, and Leo G. Carroll. It was adapted by
Frances Goodrich and Albert Hackett from the novel by Edward Streeter. Father of the Bride was nominated for Academy Awards for Best Actor in a Leading Role,
Best Picture and Best Writing, Screenplay.
</item 28>

<item 29>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 29>

<item 30>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 30>

<item 31>
For Hope
For Hope is a 1996 ABC TV movie starring Dana Delany and directed by Bob Saget. Based on Saget's sister Gay, the movie showed the experience of a young woman
fatally afflicted with the disease scleroderma. Other cast members included Tracy Nelson and Chris Demetral.
</item 31>

<item 32>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 32>

<item 33>
Practical Magic
Caralyn Kozlowski as Regina, Sally and Gillian's mother, who died of a broken heart after losing her husband to the Owens' curse.
</item 33>

<item 34>
Clara Edwards
Clara Edwards (originally Bertha Edwards, Bertha Johnson and then Clara Johnson) is a fictional character on the American television sitcom The Andy Griffith
Show (1960 -- 1968). Clara was portrayed by actress Hope Summers.
</item 34>

<item 35>
Tsilla Chelton
Tsilla Chelton (21 June 1919 – 15 July 2012) was a French actress of theatre and film, famous for playing the main role in 1990 film Tatie Danielle, in which
she was nominated for a Cesar award and as an elderly Dominican in Soeur Sourire.
</item 35>

<item 36>
Lisa de Wilde
Lisa de Wilde (born 1956) is a Canadian film and television executive, who has been the CEO of TVOntario since 2005.
</item 36>

<item 37>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle (2004 -- 2012), Lila West in the Showtime
series Dexter (2007), Gaia in the Starz miniseries Spartacus: Gods of the Arena (2011), Olivia Charles in The CW series Ringer (2011 -- 2012), Helena G. Wells
in the Syfy series Warehouse 13 (2010 -- 2014), Stahma Tarr in the Syfy series Defiance (2013 -- 2015), Fiona / the Black Fairy in the ABC series Once Upon a
Time (2016 -- 2017) and Antoinette in the CW series The Originals (2018).
</item 37>

<item 38>
Lily Rabe
Lily Rabe (born June 29, 1982) is an American actress. She received a nomination for the Tony Award for Best Actress in a Play for her performance as Portia in
The Merchant of Venice. Rabe is best known for her multiple roles on the FX anthology series American Horror Story, and her lead role as Claire Bennigan on the
ABC science fiction series The Whispers.
</item 38>

<item 39>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 39>

<item 40>
Casper (film)
Christina Ricci as Kathleen ``Kat ''Harvey, Dr. James Harvey's 13 - year - old daughter and Casper's love interest, who has lost her mother and wants to make a
friend.
</item 40>

<item 41>
Claudia Cardinale
Claudia Cardinale was born Claude Joséphine Rose Cardinale in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia, on 15 April 1938. Her
mother, Yolande Greco, was born in Tunisia to Sicilian emigrants from Trapani. Her maternal grandparents had a small shipbuilding firm in Trapani, but later
settled in La Goulette, where a large Italian community existed. Her father, Francesco Cardinale, was a railway worker, born in Gela, Sicily. Her native
languages were French, Tunisian Arabic, and the Sicilian language of her parents. She did not learn to speak Italian until she had already begun to be cast for
Italian films.
</item 41>

<item 42>
List of actors nominated for two Academy Awards in the same year
Won Best Supporting Actress The Firm Nominated Emma Thompson Best Actress The Remains of the Day Nominated Best Supporting Actress In the Name of the Father
Nominated 2002 (75th) Julianne Moore Best Actress Far from Heaven Nominated Best Supporting Actress The Hours Nominated (77th) Jamie Foxx Best Actor Ray Academy
Award! Won Best Supporting Actor Collateral Nominated 2007 (80th) Cate Blanchett Best Actress Elizabeth: The Golden Age Nominated Best Supporting Actress I'm
Not There Nominated
</item 42>

<item 43>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 43>

<item 44>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She portrayed Olivia Castle in the film Final
Destination 5 and Steffy Forrester in TV soap opera The Bold and the Beautiful, the latter earning her three Daytime Emmy Award nominations in 2012, 2013 and
2018.
</item 44>

<item 45>
List of Ghost Whisperer characters
Jim Clancy, played by David Conrad is Melinda's (Jennifer Love Hewitt) husband. He is the only cast member other than Hewitt to appear in every episode.
</item 45>

<item 46>
Dana MacDuff
He was born in Pasadena, California, to the actor Tyler MacDuff and the former Beverlie May Anderson (born 1930), who divorced in 1961. He is named for his
father's close friend, the actor Dana Andrews. He graduated in 1974 from Blair International Baccalaureate School in Pasadena. Like his father, Dana MacDuff
served in the United States Navy, having been on active duty from 1974–1977. He then worked as a page at the American Broadcasting Company. After working in
features for a time, he accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland. He returned to Hollywood in 1995 to produce
films.
</item 46>

<item 47>
Marilou Berry
Marilou Berry is the daughter of filmmaker Josiane Balasko (née Balašković) and sculptor Philippe Berry (né Benguigui), and the niece of actor Richard Berry.
Her mother is of Croatian descent, whereas her father is of Maghrebi Jewish descent. Uninterested in school studies, she left high school and enrolled at the
Conservatoire de Paris.
</item 47>

<item 48>
Sheree J. Wilson
Sheree Julienne Wilson (born December 12, 1958) is an American actress, producer, businesswoman, and model. She is best known for her roles as April Stevens
Ewing on the American primetime television series Dallas (1986 -- 1991) and as Alex Cahill - Walker on the television series Walker, Texas Ranger (1993 --
2001).
</item 48>

<item 49>
Alice de Lencquesaing
Alice de Lencquesaing (born 11 August 1991) is a French actress who appeared in Mia Hansen-Løve's 2009 film "Father of My Children" with her father Louis-Do de
Lencquesaing. She was also in the film "Summer Hours".
</item 49>

<item 50>
Dagmar Dolby
Dagmar Dolby is the widow of the surround sound pioneer Ray Dolby, who died in 2013. According to "Forbes", she has a net worth of $4.1 billion in January 2018.
</item 50>

<item 51>
Every Secret Thing (film)
Every Secret Thing is a 2014 American crime film directed by Amy J. Berg and written by Nicole Holofcener, based on a 2004 novel of the same name written by
Laura Lippman. The film stars Diane Lane, Elizabeth Banks, Dakota Fanning, Danielle Macdonald, and Nate Parker, and is notable for being Academy Award-winning
actress Frances McDormand's debut as producer. The film was released theatrically on May 15, 2015 and on home video on August 4, 2015.
</item 51>

<item 52>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 52>

<item 53>
Clancy Brown
Clarence J. ``Clancy ''Brown III (born January 5, 1959) is an American actor and voice actor known for his roles as the Kurgan in the fantasy film Highlander
(1986), Captain Byron Hadley in the prison drama film The Shawshank Redemption (1994) and Brother Justin Crowe in the television series Carnivàle (2003 --
2005). Brown has also provided his voice to many films, television series, and video games, including Lex Luthor in various media, Doctor Neo Cortex in the
Crash Bandicoot video game series, and Mr. Krabs in the animated series SpongeBob SquarePants.
</item 53>

<item 54>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 54>

<item 55>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 55>

<item 56>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 56>

<item 57>
Susan Banks
Susan Banks Eileen Davidson as Susan Banks Days of Our Lives character Portrayed by Eileen Davidson (1996 -- 98, 2014 -- 17) Brynn Thayer (2011) Stacy Haiduk
(2018 --) Duration 1996 -- 98 2011 2014 2017 -- First appearance November 4, 1996 (1996 - 11 - 04) Created by James E. Reilly Introduced by Ken Corday and Tom
Langan (1996) Ken Corday, Lisa de Cazotte and Greg Meng (2014) Ken Corday, Albert Alarr and Greg Meng (2017 -- 18) Classification Present; regular Profile Other
names Susan Delilah Banks Kristen Blake Susan Crumb show Family Siblings Sister Mary Moira Banks Thomas Banks Penelope Kent Spouse John Black (1997) Edmund
Crumb (1998 --?) Sons EJ DiMera Grandchildren Johnny DiMera Sydney DiMera
</item 57>

<item 58>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 58>

<item 59>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 59>

<item 60>
Casablanca (film)
Dooley Wilson as Sam. He was one of the few American - born members of the cast. A drummer, he had to fake playing the piano. Even after shooting had been
completed, producer Wallis considered dubbing over Wilson's voice for the songs. He had originally considered changing the character to a woman and casting
singers Hazel Scott, Lena Horne, or Ella Fitzgerald.
</item 60>

<item 61>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 61>

<item 62>
Where the Heart Is (2000 film)
After... 17 - year - old and seven months pregnant Novalee Nation (Natalie Portman) is abandoned by boyfriend Willy Jack Pickens (Dylan Bruno) at the local
Walmart in Sequoyah when she uses the restroom and buys new shoes, she meets Thelma ``Sister ''Husband (Stockard Channing) who presents her with a buckeye tree,
and Moses Whitecotton (Keith David), a local photographer who advises her to give her baby a strong name. A sickly and homeless Novalee is forced to live in the
Walmart, undetected. Novalee is also acquainted with surly librarian Forney Hull (James Frain) who looks after his alcoholic sister Mary Elizabeth (Margaret
Hoard). During a thunderstorm Novalee, alone at Walmart, goes into labor. Forney, who is now in awe of Novalee, smashes through the Walmart window to help
deliver her child whom she names Americus. Novalee instantly becomes a media darling, and in hospital is befriended by Nurse Lexie Coop (Ashley Judd).
</item 62>

<item 63>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 63>

<item 64>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 64>

<item 65>
Pollock (film)
Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination
for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed
Harris’s father had noticed that he resembled Pollock.
</item 65>

<item 66>
María Cabrera Muñoz
María Dolores Patricia Cabrera Muñoz (born 7 May 1952) is a Mexican politician from the Institutional Revolutionary Party. In 2012 she served as Deputy of the
LXI Legislature of the Mexican Congress representing Coahuila.
</item 66>

<item 67>
Tara Knowles
Tara Grace Knowles - Teller First appearance ``Pilot ''(2008) Last appearance`` A Mother's Work'' (2014) Created by Kurt Sutter Portrayed by Maggie Siff
Information Nickname (s) Doc Gender Female Occupation Attending Surgeon at St. Thomas Hospital Pediatric Surgery Neonatal Surgery Trauma Surgery Title M.D.
F.A.C.S. Spouse (s) Jax Teller Children Abel Teller Thomas Teller
</item 67>

<item 68>
The Paradine Case
The Paradine Case is a 1947 American film noir courtroom drama film, set in England, directed by Alfred Hitchcock and produced by David O. Selznick. The
screenplay was written by Selznick and an uncredited Ben Hecht, from an adaptation by Alma Reville and James Bridie of the novel by Robert Smythe Hichens. The
film stars Gregory Peck, Ann Todd, Alida Valli, Charles Laughton, Charles Coburn, Ethel Barrymore and Louis Jourdan. It tells of an English barrister who falls
in love with a woman who is accused of murder, and how it affects his relationship with his wife.
</item 68>

<item 69>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle and Lila West in the Showtime series Dexter.
She is also known for her recurring roles as Gaia in the Starz miniseries Spartacus: Gods of the Arena, as Olivia Charles in The CW series Ringer, as Helena G.
Wells in the Syfy series Warehouse 13, as Stahma Tarr in the Syfy series Defiance, and as the Black Fairy in Once Upon a Time.
</item 69>

<item 70>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 70>

<item 71>
Lisa Picard Is Famous
Lisa Picard is Famous, also known as Famous, is a 2000 comedy-drama film directed by Griffin Dunne and written by Nat DeWolf & Laura Kirk. The film stars Kirk,
DeWolf, Dunne, Daniel London, and a large number of famous actors in cameos as themselves.
</item 71>

<item 72>
Harley Quinn Smith
Smith made her acting debut in her father's film Jay and Silent Bob Strike Back, by portraying the elder Smith's usual character, Silent Bob, as a child. In
2004, she had an uncredited cameo as Tracy Colelli in the drama film Jersey Girl and two years later in the comedy film Clerks II. In 2014, she had a small role
in the thriller film Tusk, a role she reprised in 2016's Yoga Hosers. In January 2016, it was announced that Smith will play her father's character's daughter
in the half - hour comedy Hollyweed.
</item 72>

<item 73>
Albert Brooks
Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger
(Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting
Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and
desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
</item 73>

<item 74>
Karla Souza
Karla Olivares Souza (born December 11, 1985) is a Mexican actress. She is best known for her role as Laurel Castillo on the ABC legal drama series, How to Get
Away with Murder.
</item 74>

<item 75>
Big Little Lies (TV series)
Reese Witherspoon as Madeline Martha Mackenzie Nicole Kidman as Celeste Wright Shailene Woodley as Jane Chapman Alexander Skarsgård as Perry Wright, Celeste's
husband Adam Scott as Ed Mackenzie, Madeline's husband Zoë Kravitz as Bonnie Carlson, Nathan's second wife James Tupper as Nathan Carlson, Madeline's ex-husband
Jeffrey Nordling as Gordon Klein, Renata's husband Laura Dern as Renata Klein Kathryn Newton as Abigail Carlson (season 2, recurring season 1), Madeline's elder
daughter Sarah Sokolovic as Tori Bachman (season 2, recurring season 1) Meryl Streep as Mary Louise Wright (season 2), Perry's mother Crystal Fox as Elizabeth
Howard (season 2)
</item 75>

<item 76>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 76>

<item 77>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 77>

<item 78>
One Thrilling Night
The newlywed country bumpkins from Connecticut, Mr. and Mrs. Horace Jason (John Beal and Wanda McKay), check into the Hotel Clarke in New York City, prepared to
spend their first night together as a married couple. It is also their first and last night before Horace joins the Army.
</item 78>

<item 79>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 79>

<item 80>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 80>

<item 81>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 81>

<item 82>
Catherine Bach
Catherine Bach (born Catherine Bachman; March 1, 1954) is an American actress. She is known for playing Daisy Duke in the television series The Dukes of Hazzard
and Margo Dutton in African Skies. In 2012, she joined the cast of the CBS soap opera The Young and the Restless as Anita Lawson.
</item 82>

<item 83>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 83>

<item 84>
Julie Dawn Cole
Julie Dawn Cole (born 26 October 1957) is an English actress who has been active for some 40 years. She began as a child performer in what remains her best -
remembered film, 1971's Willy Wonka & the Chocolate Factory, playing the spoiled Veruca Salt. She has two children.
</item 84>

<item 85>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 85>

<item 86>
Driving Miss Daisy (play)
Character 1987 Off - Broadway cast 1st National Tour cast 2nd National Tour cast 1989 Film cast Original West End cast 2010 Broadway cast West End revival cast
Australian Tour Cast Daisy Werthan Dana Ivey Julie Harris Rosemary Prinz Jessica Tandy Wendy Hiller Vanessa Redgrave Angela Lansbury Hoke Coleburn Morgan
Freeman Brock Peters Ted Lange Morgan Freeman Clarke Peters James Earl Jones Boolie Werthan Ray Gill Stephen Root Fred Sanders Dan Aykroyd Barry Foster Boyd
Gaines
</item 86>

<item 87>
Patricia Millardet
Patricia Millardet (born 24 March 1959) is a French actress who played judge Silvia Conti in the Italian mafia series "La Piovra".
</item 87>

<item 88>
Dolores Claiborne (film)
Dolores Claiborne is a 1995 American psychological thriller drama film directed by Taylor Hackford and starring Kathy Bates, Jennifer Jason Leigh, and David
Strathairn. It is based on the novel of the same name by Stephen King. The plot focuses on the strained relationship between a mother and her daughter, largely
told through flashbacks, after her daughter arrives to her remote hometown on a Maine island where her mother has been accused of murdering the elderly woman
for whom she cared.
</item 88>

<item 89>
Julia Roberts
Her films have collectively brought box office receipts of over US $2.8 billion, making her one of the most successful actresses in terms of box office
receipts. Her most successful films include Mystic Pizza (1988), Steel Magnolias (1989), Pretty Woman (1990), Sleeping with the Enemy (1991), The Pelican Brief
(1993), My Best Friend's Wedding (1997), Notting Hill (1999), Runaway Bride (1999), Ocean's Eleven (2001), Ocean's Twelve (2004), Charlie Wilson's War (2007),
Valentine's Day (2010), Eat Pray Love (2010), Money Monster (2016), and Wonder (2017). Roberts was nominated for the Primetime Emmy Award for Outstanding
Supporting Actress in a Limited Series or Movie for her performance in the HBO television film The Normal Heart (2014).
</item 89>

<item 90>
The White Princess (miniseries)
Jodie Comer as Elizabeth ``Lizzie ''of York, the Queen of England Rebecca Benson as Margaret`` Maggie'' Plantagenet, the Queen's paternal cousin, sister of
Teddy Jacob Collins - Levy as Henry VII, the King of England, Elizabeth's husband Kenneth Cranham as Bishop (later Cardinal) John Morton, a confidant of the
King's mother Essie Davis as Dowager Queen Elizabeth Woodville, the Queen's mother Rossy de Palma as Isabella I of Castile, the Queen of Castile Richard Dillane
as Thomas Stanley, Margaret Beaufort's husband Anthony Flanagan as Francis Lovell, a Yorkist supporter Patrick Gibson as Perkin Warbeck, a pretender to the
English crown and husband of Cathy Gordon Caroline Goodall as Cecily Neville, Duchess of York, the Queen's paternal grandmother. Goodall is the only actor
appearing in both The White Queen and The White Princess.
</item 90>

<item 91>
Chrétien DuBois
Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr.,
painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film
director George Lucas. W. E. B. Du Bois is also said to be a descendant.
</item 91>

<item 92>
Marcel Bozzuffi
Marcel Bozzuffi (28 October 19281 February 1988) was a French film actor, perhaps best remembered for his role as a brutal hitman in the Oscar-winning American
film "The French Connection". In 1963, he married French actress Françoise Fabian.
</item 92>

<item 93>
The Gift of Love
The Gift of Love is a 1958 DeLuxe Color in CinemaScope film directed by Jean Negulesco and starring Lauren Bacall and Robert Stack.
</item 93>

<item 94>
The Book of Eli
Denzel Washington as Eli Gary Oldman as Carnegie Mila Kunis as Solara Ray Stevenson as Redridge Jennifer Beals as Claudia Evan Jones as Martz Joe Pingue as Hoyt
Frances de la Tour as Martha Michael Gambon as George Tom Waits as Engineer Chris Browning as Hijack Leader Malcolm McDowell as Lombardi (uncredited)
</item 94>

<item 95>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 95>

<item 96>
Lauren Koslow
Lauren Alice Koslow (born March 9, 1953) is an American actress, best known for her long - running portrayal of Kate Roberts on the NBC dramatic serial Days of
Our Lives, which she has played continuously since 1996. She previously appeared in the soaps The Bold and the Beautiful and The Young and the Restless.
</item 96>

<item 97>
Connie Clausen
Connie Clausen (born Constance Clausen on June 11, 1923, in Menasha, Wisconsin, and died September 7, 1997, in New York City) was an actress, author, and
literary agent.
</item 97>

<item 98>
David Lee (still photographer)
He is the younger brother of film director Spike Lee, and has done the still photography for all of his older brother's feature films with the exception of "Get
on the Bus" and "He Got Game". Other films he has done still photography for include "The Preacher's Wife", "The Best Man", "Pollock", "Made", "Eternal Sunshine
of the Spotless Mind", "American Gangster" and the television series "The Wire".
</item 98>

<item 99>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 99>

<item 100>
List of American Horror Story: Roanoke characters
Cricket Marlowe (portrayed by Leslie Jordan in My Roanoke Nightmare) is a famous medium who assists Lee in finding her lost daughter, Flora. Hailing from New
Orleans, Cricket has assisted on several missing persons cases with the FBI who first discovered his gift when he was nine and found keys for his grandmother.
After intercepting that there was a lost child on Roanoke Island, Cricket arrives at Shelby, Lee, and Matt's home, offering his assistance in the search for
Flora. While Lee initially was n't convinced Cricket could be of any use, she is persuaded of his abilities when he correctly identifies the place in her her
and Lee found Flora when she was hiding, as well as identifying Priscilla, an entity in which Flora had been in contact with, of which nobody knew what it was.
He summons the Butcher to learn of Flora's whereabouts, and is informed that she is being hidden by Priscilla so the Butcher wo n't kill her.
</item 100>
=== END ITEM id=f3912bd7e35533c2 ===
