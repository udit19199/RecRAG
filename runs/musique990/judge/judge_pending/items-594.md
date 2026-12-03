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

=== ITEM id=5b26f078e4d3bffd ===
Gold sentences and facts:
Sentence 0: The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the previous film, The Bourne Ultimatum (2007).
  Fact 0.0: The titular character Jason Bourne does not appear in The Bourne Legacy.
  Fact 0.1: Actor Matt Damon chose not to return for the fourth film.
  Fact 0.2: Matt Damon chose not to return for the fourth film because Paul Greengrass was not directing.
  Fact 0.3: Bourne is shown in pictures in The Bourne Legacy.
  Fact 0.4: Bourne is mentioned by name several times throughout The Bourne Legacy.
  Fact 0.5: Tony Gilroy is the co-screenwriter of the first three films of the Bourne series.
  Fact 0.6: Tony Gilroy sought to continue the story of the film series without changing its key events.
  Fact 0.7: Parts of The Bourne Legacy take place at the same time as the previous film, The Bourne Ultimatum (2007).
Sentence 1: The Bourne Betrayal is the title for the novel by Eric Van Lustbader and the fifth novel in the Jason Bourne series created by Robert Ludlum. It was published in June 2007. It is Lustbader's second Bourne novel, following "The Bourne Legacy" that was published in 2004. Lustbader has written a sequel to "The Bourne Betrayal" titled "The Bourne Sanction".
  Fact 1.0: The Bourne Betrayal is the title of the novel by Eric Van Lustbader.
  Fact 1.1: The Bourne Betrayal is the fifth novel in the Jason Bourne series created by Robert Ludlum.
  Fact 1.2: The Bourne Betrayal was published in June 2007.
  Fact 1.3: The Bourne Betrayal is Lustbader's second Bourne novel.
  Fact 1.4: Lustbader's first Bourne novel was The Bourne Legacy, published in 2004.
  Fact 1.5: Lustbader has written a sequel to The Bourne Betrayal titled The Bourne Sanction.

Retrieved items:
<item 1>
Bourne (film series)
Producer Frank Marshall said Universal Pictures is hoping to plan a sequel to Jason Bourne, making it the sixth Bourne film. He also stated that a sequel to The
Bourne Legacy featuring Renner's Cross is unlikely although he did not explicitly rule it out. However, in March 2017, Matt Damon cast doubt upon a sequel,
hinting that people ``might be done ''with the character.
</item 1>

<item 2>
The Bourne Ultimatum
The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum and a sequel to "The Bourne Supremacy" (1986). First published in 1990, it was the
last Bourne novel to be written by Ludlum himself. Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.
</item 2>

<item 3>
Bourne (film series)
Film U.S. release date Director Screenwriter (s) Story by Producer (s) The Bourne Identity June 14, 2002 (2002 - 06 - 14) Doug Liman Tony Gilroy and William
Blake Herron Doug Liman, Patrick Crowley and Richard N. Gladstein The Bourne Supremacy July 23, 2004 (2004 - 07 - 23) Paul Greengrass Tony Gilroy Frank
Marshall, Patrick Crowley and Paul L. Sandberg The Bourne Ultimatum August 3, 2007 (2007 - 08 - 03) Tony Gilroy, Scott Z. Burns and George Nolfi Tony Gilroy The
Bourne Legacy August 10, 2012 (2012 - 08 - 10) Tony Gilroy Tony Gilroy and Dan Gilroy Frank Marshall, Patrick Crowley, Jeffrey M. Weiner and Ben Smith Jason
Bourne July 29, 2016 (2016 - 07 - 29) Paul Greengrass Paul Greengrass and Christopher Rouse Matt Damon, Paul Greengrass, Gregory Goodman, Frank Marshall,
Jeffrey M. Weiner and Ben Smith
</item 3>

<item 4>
The Bourne Ultimatum (film)
The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was
written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason
Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August
2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
</item 4>

<item 5>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 5>

<item 6>
13 Hours: The Secret Soldiers of Benghazi
On January 14, 2015, John Krasinski was cast in the film, to play one of the lead roles, a former US Navy SEAL. On February 3, Pablo Schreiber also signed on to
star in the film, playing Kris "Tanto" Paronto, one of the six-man security team. On February 6, James Badge Dale was set to star, as the leader of the security
team. Max Martini was cast as another member of the security team on February 17, 2015. David Denman signed on to star in the film on March 3, 2015, playing
Boon, an elite sniper. On March 5, 2015, THR reported that Dominic Fumusa also signed on, to play John "Tig" Tiegen, one of the members of the security team,
who is also a former Marine with weapons expertise. Freddie Stroma was added to the cast on March 17, 2015 to play the role of an undercover CIA officer in
Libya. On May 7, 2015, Toby Stephens was set to play Glen "Bub" Doherty, another of the security team members.
</item 6>

<item 7>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 7>

<item 8>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 8>

<item 9>
The Bourne Deception
The Bourne Deception is the title for the novel by Eric Van Lustbader and the seventh novel in the Jason Bourne series created by Robert Ludlum. It was released
on June 9, 2009. It is Lustbader's fourth Bourne novel, following "The Bourne Sanction," which was published in 2008.
</item 9>

<item 10>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 10>

<item 11>
Miles Straume
Miles Straume is a fictional character played by Ken Leung on the ABC television series "Lost". Miles is introduced early in the fourth season as a hotheaded
and sarcastic medium as a crew member aboard the freighter called the "Kahana" that is offshore the island where most of "Lost" takes place. Miles arrives on
the island and is eventually taken captive by John Locke (played by Terry O'Quinn), who suspects that those on the freighter are there to harm his fellow crash
survivors of Oceanic Airlines Flight 815 and expose the island to the general public. Miles is on a mission to obtain Ben Linus (Michael Emerson); instead, he
tries to cut a deal with Ben to lie to Miles's employer Charles Widmore (Alan Dale) that Ben is dead.
</item 11>

<item 12>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 12>

<item 13>
The Bourne Legacy (film)
The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul
Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three
films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the
previous film, The Bourne Ultimatum (2007).
</item 13>

<item 14>
The Bourne Sanction
The Bourne Sanction is the title for the novel by Eric Van Lustbader and the sixth novel in the Jason Bourne series created by Robert Ludlum. It was released on
July 29, 2008. It is Lustbader's third Bourne novel, following "The Bourne Betrayal" that was published in 2007.
</item 14>

<item 15>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the Jason
Bourne novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by The Bourne Identity (2002), The Bourne Supremacy (2004), and
The Bourne Ultimatum (2007). Although this film has the same title as Van Lustbader's first Bourne novel, The Bourne Legacy, the actual screenplay bears little
resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross (played by
Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 15>

<item 16>
The Bourne Betrayal
The Bourne Betrayal is the title for the novel by Eric Van Lustbader and the fifth novel in the Jason Bourne series created by Robert Ludlum. It was published
in June 2007. It is Lustbader's second Bourne novel, following "The Bourne Legacy" that was published in 2004. Lustbader has written a sequel to "The Bourne
Betrayal" titled "The Bourne Sanction".
</item 16>

<item 17>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 17>

<item 18>
The Bourne Supremacy
The Bourne Supremacy is the second Jason Bourne novel written by Robert Ludlum, first published in 1986. It is the sequel to Ludlum's bestseller "The Bourne
Identity" (1980) and precedes Ludlum's final Bourne novel, "The Bourne Ultimatum" (1990).
</item 18>

<item 19>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 19>

<item 20>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the "Jason
Bourne" novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by "The Bourne Identity" (2002), "The Bourne Supremacy" (2004),
and "The Bourne Ultimatum" (2007). Although this film has the same title as Van Lustbader's first "Bourne" novel, "The Bourne Legacy", the actual screenplay
bears little resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross
(played by Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 20>
=== END ITEM id=5b26f078e4d3bffd ===

=== ITEM id=c950792c74b0827a ===
Gold sentences and facts:
Sentence 0: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 0.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 0.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 0.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 1: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 1.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 1.1: WWNQ serves the Columbia, South Carolina market.
  Fact 1.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 1.3: WWNQ broadcasts a country music format branded as 94.3 The Dude.
Sentence 2: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 2.0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 2.1: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 2.2: The cotton gin made short-staple cotton profitable.
  Fact 2.3: Short-staple cotton was more easily grown in the upland areas.
  Fact 2.4: Cotton quickly became South Carolina's major export commodity.
  Fact 2.5: The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted.
  Fact 2.6: Slaves were the primary labor force within Charleston.
  Fact 2.7: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 3: The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina, along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
  Fact 3.0: The film was shot entirely on location in South Carolina.
  Fact 3.1: Filming included Charleston.
  Fact 3.2: Filming included Rock Hill, used for many of the battle scenes.
  Fact 3.3: Filming included Lowrys, used for the farm of Benjamin Martin.
  Fact 3.4: Filming included nearby Fort Lawn.
  Fact 3.5: Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown.
  Fact 3.6: Other scenes were filmed at Middleton Place in Charleston, South Carolina.
  Fact 3.7: Other scenes were filmed at the Cistern Yard on the campus of College of Charleston.
  Fact 3.8: Other scenes were filmed at Hightower Hall and Homestead House at Brattonsville, South Carolina.
  Fact 3.9: Other scenes were filmed at the grounds of the Brattonsville Plantation in McConnells, South Carolina.
  Fact 3.10: Producer Mark Gordon said the production team 'tried their best to be as authentic as possible' because the backdrop was serious history.
  Fact 3.11: Producer Mark Gordon said the production gave attention to details in period dress.
  Fact 3.12: Producer Dean Devlin and the film's costume designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.

Retrieved items:
<item 1>
United States
The United States of America (USA), commonly known as the United States (U.S.) or America, is a federal republic composed of 50 states, a federal district, five
major self - governing territories, and various possessions. At 3.8 million square miles (9.8 million km) and with over 325 million people, the United States is
the world's third - or fourth - largest country by total area and the third-most populous. The capital is Washington, D.C., and the largest city by population
is New York City. Forty - eight states and the capital's federal district are contiguous and located in North America between Canada and Mexico. The state of
Alaska is in the northwest corner of North America, bordered by Canada to the east and across the Bering Strait from Russia to the west. The state of Hawaii is
an archipelago in the mid-Pacific Ocean. The U.S. territories are scattered about the Pacific Ocean and the Caribbean Sea, stretching across nine official time
zones. The extremely diverse geography, climate, and wildlife of the United States make it one of the world's 17 megadiverse countries.
</item 1>

<item 2>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 2>

<item 3>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 3>

<item 4>
Maine
State of Maine État de Maine (French) Flag Seal Nickname (s): ``The Pine Tree State ''`` Vacationland'' Motto (s): ``Dirigo ''(Latin for`` I lead'', ``I guide
'', or`` I direct'') State song (s): ``State of Maine Song ''Official language None Spoken languages English: 92% French: 5% Other: ≤ 3% Demonym Mainer Capital
Augusta Largest city Portland Largest metro Greater Portland Area Ranked 39th Total 35,385 sq mi (91,646 km) Width 210 miles (338 km) Length 320 miles (515 km)%
water 13.5 Latitude 42 ° 58 ′ N to 47 ° 28 ′ N Longitude 66 ° 57 ′ W to 71 ° 5 ′ W Population Ranked 42nd Total 1,335,907 (2017 est.)
</item 4>

<item 5>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 5>

<item 6>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 6>

<item 7>
New England
The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger
than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana.
The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
</item 7>

<item 8>
Traitor or Patriot
Traitor or Patriot (Original French-language title: Traître ou Patriote) is a Quebec documentary produced by the National Film Board of Canada (NFB) in 2000. It
is directed by and starring Jacques Godbout. Its style belongs to the Quebec cinéma direct school of filmmaking.
</item 8>

<item 9>
Williamsburg: the Story of a Patriot
Williamsburg: the Story of a Patriot, often called The Patriot, is an orientation film produced by Paramount Pictures and the Colonial Williamsburg Foundation
in 1957. It has the distinction of being the longest-running motion picture in history, having been shown continually in the Colonial Williamsburg Visitor
Center for over five decades. On September 20, 2002, it was seen by the 30 millionth viewer.
</item 9>

<item 10>
United States
The United States of America (USA), commonly known as the United States (U.S.) or America (/ əˈmɛrɪkə /), is a federal republic composed of 50 states, a federal
district, five major self - governing territories, and various possessions. Forty - eight states and the federal district are contiguous and located in North
America between Canada and Mexico. The state of Alaska is in the northwest corner of North America, bordered by Canada to the east and across the Bering Strait
from Russia to the west. The state of Hawaii is an archipelago in the mid-Pacific Ocean. The U.S. territories are scattered about the Pacific Ocean and the
Caribbean Sea, stretching across nine official time zones. The extremely diverse geography, climate and wildlife of the United States make it one of the world's
17 megadiverse countries.
</item 10>
=== END ITEM id=c950792c74b0827a ===

=== ITEM id=27ae9cf2d0c8b6d6 ===
Gold sentences and facts:
Sentence 0: Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983. The show starred Betty White, who won an Emmy award for her work on the show, with Steve Day announcing.
  Fact 0.0: Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983.
  Fact 0.1: The show starred Betty White.
  Fact 0.2: Betty White won an Emmy award for her work on the show.
  Fact 0.3: Steve Day was the announcer of the show.
Sentence 1: In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
  Fact 1.0: In 1964, CBS established its own UK distribution with the acquisition of Oriole Records.
  Fact 1.1: EMI continued to distribute Epic and Okeh label material on the Columbia label in the UK until 1968.
  Fact 1.2: The distribution deal with EMI expired in 1968.
  Fact 1.3: CBS took over distribution in 1968.
Sentence 2: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 2.0: The television industry developed in New York and is a significant employer in the city's economy.
  Fact 2.1: The three major American broadcast networks ABC, CBS, and NBC are all headquartered in New York.
  Fact 2.2: Many cable networks are based in New York City.
  Fact 2.3: Cable networks based in New York City include MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 2.4: The City of New York operates a public broadcast service, NYCTV.
  Fact 2.5: NYCTV has produced several original Emmy Award-winning shows.
  Fact 2.6: The NYCTV shows cover music and culture in city neighborhoods and city government.

Retrieved items:
<item 1>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 1>

<item 2>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 2>

<item 3>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 3>

<item 4>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 4>

<item 5>
Just Men!
Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983. The show starred Betty White, who won an Emmy award for her work
on the show, with Steve Day announcing.
</item 5>

<item 6>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 6>

<item 7>
Men Behaving Badly
Men Behaving Badly is a British sitcom that was created and written by Simon Nye. It follows the lives of Gary Strang (Martin Clunes) and his flatmates Dermot
Povey (Harry Enfield; series 1 only) and Tony Smart (Neil Morrissey; series 2 onwards). It was first broadcast on ITV in 1992. A total of six series were made,
along with a Christmas special and a trilogy of episodes that make up the feature length "last orders".
</item 7>

<item 8>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 8>

<item 9>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 9>

<item 10>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 10>
=== END ITEM id=27ae9cf2d0c8b6d6 ===

=== ITEM id=1a6fb32282abeaeb ===
Gold sentences and facts:
Sentence 0: John Knox (1505–1572), a Scot who had spent time studying under Calvin in Geneva, returned to Scotland and urged his countrymen to reform the Church in line with Calvinist doctrines. After a period of religious convulsion and political conflict culminating in a victory for the Protestant party at the Siege of Leith the authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560. The Church was eventually organised by Andrew Melville along Presbyterian lines to become the national Church of Scotland. King James VI and I moved the Church of Scotland towards an episcopal form of government, and in 1637, James' successor, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church of Scotland to use the Book of Common Prayer. What resulted was an armed insurrection, with many Scots signing the Solemn League and Covenant. The Covenanters would serve as the government of Scotland for nearly a decade, and would also send military support to the Parliamentarians during the English Civil War. Following the restoration of the monarchy in 1660, Charles II, despite the initial support that he received from the Covenanters, reinstated an episcopal form of government on the church.
  Fact 0.0: John Knox (1505–1572) was a Scot.
  Fact 0.1: John Knox had spent time studying under Calvin in Geneva.
  Fact 0.2: John Knox returned to Scotland.
  Fact 0.3: John Knox urged his countrymen to reform the Church in line with Calvinist doctrines.
  Fact 0.4: A period of religious convulsion and political conflict in Scotland culminated in a victory for the Protestant party at the Siege of Leith.
  Fact 0.5: The authority of the Church of Rome in Scotland was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560.
  Fact 0.6: The Church of Scotland was eventually organised by Andrew Melville along Presbyterian lines.
  Fact 0.7: The Church of Scotland was organised to become the national Church of Scotland.
  Fact 0.8: King James VI and I moved the Church of Scotland towards an episcopal form of government.
  Fact 0.9: Charles I was the successor of King James VI and I.
  Fact 0.10: In 1637, Charles I and William Laud attempted to force the Church of Scotland to use the Book of Common Prayer.
  Fact 0.11: William Laud was the Archbishop of Canterbury.
  Fact 0.12: The 1637 attempt resulted in an armed insurrection, with many Scots signing the Solemn League and Covenant.
  Fact 0.13: The Covenanters would serve as the government of Scotland for nearly a decade.
  Fact 0.14: The Covenanters would send military support to the Parliamentarians during the English Civil War.
  Fact 0.15: Following the restoration of the monarchy in 1660, Charles II reinstated an episcopal form of government on the church.
  Fact 0.16: Charles II had received initial support from the Covenanters.
Sentence 1: The First Blast of the Trumpet Against the Monstruous Regiment of Women is a polemical work by the Scottish reformer John Knox, published in 1558. It attacks female monarchs, arguing that rule by females is contrary to the Bible.
  Fact 1.0: The First Blast of the Trumpet Against the Monstruous Regiment of Women is a polemical work by the Scottish reformer John Knox.
  Fact 1.1: The First Blast of the Trumpet Against the Monstruous Regiment of Women was published in 1558.
  Fact 1.2: The First Blast of the Trumpet Against the Monstruous Regiment of Women attacks female monarchs.
  Fact 1.3: The First Blast of the Trumpet Against the Monstruous Regiment of Women argues that rule by females is contrary to the Bible.

Retrieved items:
<item 1>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 1>

<item 2>
The Feminine Mystique
The Feminine Mystique is a book written by Betty Friedan which is widely credited with sparking the beginning of second - wave feminism in the United States. It
was published on February 19, 1963 by W.W. Norton.
</item 2>

<item 3>
Margaret McWade
Two years after performing in her last movie, Margaret McWade died on April 1, 1956, in Los Angeles at the age of 83. She was buried in her hometown of Chicago,
Illinois, in the Rosehill Cemetery.
</item 3>

<item 4>
Diana E. H. Russell
Diana E. H. Russell (born 6 November 1938) is a feminist writer and activist. Born and raised in Cape Town, South Africa, she moved to England in 1957, and then
to the United States in 1961. For the past 45 years she has been engaged in research on sexual violence against women and girls. She has written numerous books
and articles on rape, including marital rape, femicide, incest, misogynist murders of women, and pornography. For "The Secret Trauma", she was co-recipient of
the 1986 C. Wright Mills Award. She was also the recipient of the 2001 Humanist Heroine Award from the American Humanist Association. She was also an organizer
of the First International Tribunal on Crimes against Women, in Brussels in March 1976.
</item 4>

<item 5>
Age of Enlightenment
The first significant work that expressed scientific theory and knowledge expressly for the laity, in the vernacular, and with the entertainment of readers in
mind, was Bernard de Fontenelle's Conversations on the Plurality of Worlds (1686). The book was produced specifically for women with an interest in scientific
writing and inspired a variety of similar works. These popular works were written in a discursive style, which was laid out much more clearly for the reader
than the complicated articles, treatises, and books published by the academies and scientists. Charles Leadbetter's Astronomy (1727) was advertised as "a Work
entirely New" that would include "short and easie  [sic] Rules and Astronomical Tables." The first French introduction to Newtonianism and the Principia was
Eléments de la philosophie de Newton, published by Voltaire in 1738. Émilie du Châtelet's translation of the Principia, published after her death in 1756, also
helped to spread Newton's theories beyond scientific academies and the university.
</item 5>

<item 6>
Christoph Froschauer
Christoph Froschauer (ca. 1490 – 1 April 1564) was the first printer in Zurich, notably for printing the Froschauer Bible, the Zwinglian Bible translation. His
workshop is the nucleus of the Orell Füssli publishing house.
</item 6>

<item 7>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 7>

<item 8>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 8>

<item 9>
The Woman in the Advocate's Gown
The Woman in the Advocate's Gown (German: Die Frau im Talar) is a 1929 Norwegian-German silent drama film directed by Adolf Trotz and starring Aud Egede-Nissen,
Paul Richter and Fritz Kortner. A female lawyer commits suicide after discovering the forgery case she is prosecuting had been committed by her own father.
</item 9>

<item 10>
Ellen Dickson
Ellen Dickson (18194 July 1878) was an English composer who also used the pseudonym Dolores Dickson. She was born in Woolwich, England and died in Lyndhurst,
England.
</item 10>

<item 11>
Mary Anning
After her death in 1847, her unusual life story attracted increasing interest. An uncredited author in All the Year Round, edited by Charles Dickens, wrote of
her in 1865 that ``(t) he carpenter's daughter has won a name for herself, and has deserved to win it. ''It has often been claimed that her story was the
inspiration for the 1908 tongue - twister`` She sells seashells on the seashore'' by Terry Sullivan. In 2010, one hundred and sixty - three years after her
death, the Royal Society included Anning in a list of the ten British women who have most influenced the history of science.
</item 11>

<item 12>
Hermine Kittel
Hermine Kittel (December 2, 1879 – April 7, 1948) was an Austrian contralto from Vienna. She studied singing with Amalie Materna in Vienna. She made her
operatic debut in 1897 in Ljubljana. Kittle first sang under Gustav Mahler at the Vienna Hofoper (Vienna State Opera) and later premiered in a revision of
"Ariadne auf Naxos". She sang at the Bayreuth Festival in 1902 and 1908, where she sang Erda in "Der Ring des Nibelungen". She also sang at the Salzburg
Festival, where she often played Marcellina in "The Marriage of Figaro".
</item 12>

<item 13>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 13>

<item 14>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 14>

<item 15>
Frieda Robscheit-Robbins
Frieda S. Robscheit-Robbins (8 June 1888 – 18 December 1973) was a German-born American pathologist who worked closely with George Hoyt Whipple, conducting
research into the use of liver tissue in treatment of pernicious anaemia, co-authoring 21 papers between 1925 and 1930. Whipple received a Nobel Prize in 1934
in recognition of this work, but Robscheit-Robbins was not recognized in this award, although Whipple did share the prize money with her. Had she won the Nobel
Prize alongside Whipple, Robscheit-Robbins would have been the second woman after Marie Curie to win the prestigious international award, and the first American
woman to do so.
</item 15>

<item 16>
A Prisoner of Birth
A Prisoner of Birth is a mystery novel by English author Jeffrey Archer, first published on 6 March 2008 by Macmillan. This book is a contemporary retelling of
Dumas's "The Count of Monte Cristo". The novel saw Archer return to the first place in the fiction best-seller list for the first time in a decade.
</item 16>

<item 17>
Francesca Vanini-Boschi
Francesca Vanini-Boschi (died 1744) was an Italian contralto singer of the 18th century. She is best remembered for her association with the composer George
Frideric Handel, for whom she sang both in Italy and in London.
</item 17>

<item 18>
Edmund Burke
The most famous passage in Burke's Reflections was his description of the events of 5–6 October 1789 and the part of Marie-Antoinette in them. Burke's account
differs little from modern historians who have used primary sources. His use of flowery language to describe it, however, provoked both praise and criticism.
Philip Francis wrote to Burke saying that what he wrote of Marie-Antoinette was "pure foppery". Edward Gibbon, however, reacted differently: "I adore his
chivalry". Burke was informed by an Englishman who had talked with the Duchesse de Biron, that when Marie-Antoinette was reading the passage, she burst into
tears and took considerable time to finish reading it. Price had rejoiced that the French king had been "led in triumph" during the October Days, but to Burke
this symbolised the opposing revolutionary sentiment of the Jacobins and the natural sentiments of those who shared his own view with horror—that the ungallant
assault on Marie-Antoinette—was a cowardly attack on a defenceless woman.
</item 18>

<item 19>
Johannes Schüssler
The first edition of any of the works of Josephus consists of the fourth-century Latin translation of The Jewish War ascribed to Rufinus, and the sixth-century
translation of the Jewish Antiquities made at the behest of Cassiodorus. Printed only 14 years after Gutenberg's Bible, it is the first dated book of the
printer J. Schüssler in Augsburg.
</item 19>

<item 20>
Henry Scott Holland
While at St Paul's Cathedral Holland delivered a sermon in May 1910 following the death of King Edward VII, titled Death the King of Terrors, in which he
explores the natural but seemingly contradictory responses to death: the fear of the unexplained and the belief in continuity. It is from his discussion of the
latter that perhaps his best - known writing, Death is nothing at all, is drawn:
</item 20>

<item 21>
Histoire de ma vie
From 1838 to 1960, all the editions of the memoirs were derived from the bowdlerized editions produced in German and French in the early nineteenth century.
Arthur Machen used one of these inaccurate versions for his English translation published in 1894 which remained the standard English edition for many years.
</item 21>

<item 22>
Gladys Bronwyn Stern
Gladys Bronwyn Stern or GB Stern (17 June 1890 – 20 September 1973), born Gladys "Bertha" Stern in London, England, wrote many novels, short stories, plays,
memoirs, biographies and literary criticism.
</item 22>

<item 23>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 23>

<item 24>
Age of Enlightenment
Francesco Algarotti, writing for a growing female audience, published Il Newtonianism per le dame, which was a tremendously popular work and was translated from
Italian into English by Elizabeth Carter. A similar introduction to Newtonianism for women was produced by Henry Pembarton. His A View of Sir Isaac Newton's
Philosophy was published by subscription. Extant records of subscribers show that women from a wide range of social standings purchased the book, indicating the
growing number of scientifically inclined female readers among the middling class. During the Enlightenment, women also began producing popular scientific works
themselves. Sarah Trimmer wrote a successful natural history textbook for children titled The Easy Introduction to the Knowledge of Nature (1782), which was
published for many years after in eleven editions.
</item 24>

<item 25>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 25>

<item 26>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 26>

<item 27>
Lord of the Nutcracker Men
Lord of the Nutcracker Men is a novel by Canadian author Iain Lawrence that takes place in England during the first year of World War I. The book was first
published in October 2001 by the Delacorte Press, and it was later reprinted in May 2003 by Dell-Laurel Leaf, an imprint of a division of Random House, Inc. The
book has become a bestseller, and is included in the required reading lists of many American high schools.
</item 27>

<item 28>
Testament of Youth
Testament of Youth is the first instalment, covering 1900–1925, in the memoir of Vera Brittain (1893–1970). It was published in 1933. Brittain's memoir
continues with "Testament of Experience", published in 1957, and encompassing the years 1925–1950. Between these two books comes "Testament of Friendship"
(published in 1940), which is essentially a memoir of Brittain's close colleague and friend Winifred Holtby. A final segment of memoir, to be called "Testament
of Faith" or "Testament of Time", was planned by Brittain but remained unfinished at her death.
</item 28>

<item 29>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 29>

<item 30>
Betty Friedan
Betty Friedan ( February 4, 1921 – February 4, 2006) was an American feminist writer and activist. A leading figure in the women's movement in the United
States, her 1963 book The Feminine Mystique is often credited with sparking the second wave of American feminism in the 20th century. In 1966, Friedan
co-founded and was elected the first president of the National Organization for Women (NOW), which aimed to bring women "into the mainstream of American society
now [in] fully equal partnership with men."
</item 30>

<item 31>
The First Blast of the Trumpet Against the Monstruous Regiment of Women
The First Blast of the Trumpet Against the Monstruous Regiment of Women is a polemical work by the Scottish reformer John Knox, published in 1558. It attacks
female monarchs, arguing that rule by females is contrary to the Bible.
</item 31>

<item 32>
Lady Arbella Stuart
Lady Arbella Stuart (1575 – 25 September 1615) (or Arabella, or Stewart) was an English noblewoman who was considered a possible successor to Queen Elizabeth I
of England.
</item 32>

<item 33>
Ona Munson
Ona Munson (born Owena Wolcott; June 16, 1903 -- February 11, 1955) was an American actress perhaps best known for her portrayal of madam Belle Watling in Gone
with the Wind (1939).
</item 33>

<item 34>
Bernard of Saxe-Weimar
Bernard of Saxe-Weimar (; 16 August 160418 July 1639) was a German prince and general in the Thirty Years' War.
</item 34>

<item 35>
Jennifer Higdon
Jennifer Higdon (born December 31, 1962) is an American composer of classical music and composition teacher. She has received many awards including the 2010
Pulitzer Prize in Music for her Violin Concerto and a 2009 Grammy Award for Best Contemporary Classical Composition for her Percussion Concerto.
</item 35>

<item 36>
Thomas Trantino
Thomas Trantino (born February 11, 1938) is an American convicted murderer who was sentenced to life in prison for the execution style shooting deaths in 1963
of two police officers in Lodi, New Jersey. He was sentenced to death by electrocution, which was commuted to life in prison after the death penalty was
abolished in the 1970s. This began a long battle for parole, which continued until his release from prison in 2002.
</item 36>

<item 37>
Annette Richardson Dinwoodey
Annette Richardson Dinwoodey (February 17, 1906 – January 21, 2007) was an American radio singer and centenarian. She sang with the Mormon Tabernacle Choir from
1971 to 1973. She was a contralto.
</item 37>

<item 38>
Mary E. Switzer
Mary Elizabeth Switzer (February 16, 1900 - October 16, 1971) was an American public administrator and social reformer. She is best remembered for her work on
the 1954 Vocational Rehabilitation Act, which provided a great expansion of vocational rehabilitation service for people with disabilities. She publicized the
government's growing role in vocational rehabilitation and encouraged expansion of vocational rehabilitation projects among non-governmental organizations.
</item 38>

<item 39>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 39>

<item 40>
Flora L. Thornton
Flora Laney Thornton (November 1, 1913 – May 7, 2010) was an American Broadway actress and philanthropist from Los Angeles, California.
</item 40>

<item 41>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 41>

<item 42>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 42>

<item 43>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 43>

<item 44>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 44>

<item 45>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 45>

<item 46>
A Jury of Her Peers
"A Jury of Her Peers", written in 1917, is a short story by Susan Glaspell, loosely based on the 1900 murder of John Hossack (not the famed abolitionist), which
Glaspell covered while working as a journalist for the Des Moines Daily News. It is seen as an example of early feminist literature because two female
characters are able to solve a mystery that the male characters cannot. They are aided by their knowledge of women's psychology.
</item 46>

<item 47>
The Dice Spelled Murder
The Dice Spelled Murder, by American novelist Al Fray, was published in 1957 by Dell Publishing Company, Inc. as a Dell (paperback) First Edition. The jacket
notes
</item 47>

<item 48>
Rhoda Delaval
Rhoda Delaval was born on 1 July 1725 to Captain Francis Blake Delaval (the elder) and Rhoda Apreece and baptized at St George's, Hanover Square in London on 22
July 1725. She was their oldest daughter of 12 children. Her siblings were Anne Hussey, Mary Elizabeth, Sarah, Robert, George, Henry, Ralph, Francis, Edward,
Thomas, John. Two years after her birth, her brother, Sir Francis Blake Delaval (the younger) (1727–1771) was born. A brother George, who died as a young adult,
also pursued the art of painting with her instructor, Arthur Pond. She was known to be a talented, beautiful woman. One of her sisters was Sarah, Countess of
Mexborough.
</item 48>

<item 49>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 49>

<item 50>
Jane Stafford
Jane Stafford (1899–1991) was an American medical writer and chemist. She wrote a nationally syndicated newspaper column called "Your Health - Here's How" and
worked for Science Service. She wrote about cancer, polio, heart disease, influenza, sexually transmitted disease, and vitamins.
</item 50>
=== END ITEM id=1a6fb32282abeaeb ===
