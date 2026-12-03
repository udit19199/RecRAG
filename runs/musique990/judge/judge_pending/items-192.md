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

=== ITEM id=6ac45125ecd276a9 ===
Gold sentences and facts:
Sentence 0: When World War II threatens to shut down Major League Baseball, candy magnate and Cubs owner Walter Harvey (Garry Marshall) persuades his fellow owners to bankroll a women's league. Ira Lowenstein (David Strathairn) is put in charge, and Ernie Capadino (Jon Lovitz) is sent out to recruit players. Capadino attends an industrial - league softball game in rural Oregon and likes what he sees in Dottie, the catcher for a local dairy's team. Dottie turns down Capadino's offer, happy with her simple farm life while waiting for her husband Bob (Bill Pullman) to come back from the war. Her sister and teammate, Kit (Lori Petty), however, is desperate to get away and make something of herself. Capadino is not impressed by Kit's hitting performance, but agrees to take her along if she can change Dottie's mind. Dottie agrees, but only for her sister's sake.
  Fact 0.0: World War II threatens to shut down Major League Baseball.
  Fact 0.1: Candy magnate and Cubs owner Walter Harvey, played by Garry Marshall, persuades his fellow owners to bankroll a women's league.
  Fact 0.2: Ira Lowenstein, played by David Strathairn, is put in charge of the women's league.
  Fact 0.3: Ernie Capadino, played by Jon Lovitz, is sent out to recruit players.
  Fact 0.4: Capadino attends an industrial-league softball game in rural Oregon.
  Fact 0.5: Capadino likes what he sees in Dottie, the catcher for a local dairy's team.
  Fact 0.6: Dottie turns down Capadino's offer.
  Fact 0.7: Dottie is happy with her simple farm life.
  Fact 0.8: Dottie is waiting for her husband Bob, played by Bill Pullman, to come back from the war.
  Fact 0.9: Kit, Dottie's sister and teammate, is played by Lori Petty.
  Fact 0.10: Kit is desperate to get away and make something of herself.
  Fact 0.11: Capadino is not impressed by Kit's hitting performance.
  Fact 0.12: Capadino agrees to take Kit along if Kit can change Dottie's mind.
  Fact 0.13: Dottie agrees, but only for her sister Kit's sake.
Sentence 1: Thelma & Louise is a 1991 American road film directed by Ridley Scott and written by Callie Khouri. It stars Geena Davis as Thelma and Susan Sarandon as Louise, two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael Madsen, and Brad Pitt, whose career was launched by the film.
  Fact 1.0: Thelma & Louise is a 1991 American road film.
  Fact 1.1: Thelma & Louise was directed by Ridley Scott.
  Fact 1.2: Thelma & Louise was written by Callie Khouri.
  Fact 1.3: Geena Davis stars as Thelma in Thelma & Louise.
  Fact 1.4: Susan Sarandon stars as Louise in Thelma & Louise.
  Fact 1.5: Thelma and Louise are two friends who embark on a road trip with unforeseen consequences.
  Fact 1.6: The supporting cast of Thelma & Louise includes Harvey Keitel.
  Fact 1.7: The supporting cast of Thelma & Louise includes Michael Madsen.
  Fact 1.8: The supporting cast of Thelma & Louise includes Brad Pitt.
  Fact 1.9: Brad Pitt's career was launched by Thelma & Louise.

Retrieved items:
<item 1>
The Two of Us: My Life with John Thaw
The Two of Us: My Life with John Thaw () is a 2004 biography written by British actress Sheila Hancock. It is a double biography that focuses on the lives of
both Sheila Hancock and her husband John Thaw (also an actor), and tells the story of their lives and their 28-year marriage.
</item 1>

<item 2>
Thelma & Louise
Thelma & Louise is a 1991 American road film directed by Ridley Scott and written by Callie Khouri. It stars Geena Davis as Thelma and Susan Sarandon as Louise,
two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael Madsen, and Brad Pitt, whose career was
launched by the film.
</item 2>

<item 3>
Thelma & Louise
Thelma & Louise is a 1991 American road film produced by Ridley Scott and Mimi Polk Gitlin, directed by Scott and written by Callie Khouri. It stars Geena Davis
as Thelma and Susan Sarandon as Louise, two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael
Madsen, and Brad Pitt, whose career was launched by the film.
</item 3>

<item 4>
List of Bewitched characters
Louise Tate (Irene Vernon, and, after Vernon's departure from the show, Kasey Rogers) is Larry's wife and Samantha's closest mortal friend. Louise Tate was
played by Irene Vernon during the first two seasons and then replaced by Kasey Rogers, who wore a short black wig to appear similar to Vernon. According to
Rogers,
</item 4>

<item 5>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 5>

<item 6>
Driving Miss Daisy (play)
Character 1987 Off - Broadway cast 1st National Tour cast 2nd National Tour cast 1989 Film cast Original West End cast 2010 Broadway cast West End revival cast
Australian Tour Cast Daisy Werthan Dana Ivey Julie Harris Rosemary Prinz Jessica Tandy Wendy Hiller Vanessa Redgrave Angela Lansbury Hoke Coleburn Morgan
Freeman Brock Peters Ted Lange Morgan Freeman Clarke Peters James Earl Jones Boolie Werthan Ray Gill Stephen Root Fred Sanders Dan Aykroyd Barry Foster Boyd
Gaines
</item 6>

<item 7>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 7>

<item 8>
A League of Their Own
When World War II threatens to shut down Major League Baseball, candy magnate and Cubs owner Walter Harvey (Garry Marshall) persuades his fellow owners to
bankroll a women's league. Ira Lowenstein (David Strathairn) is put in charge, and Ernie Capadino (Jon Lovitz) is sent out to recruit players. Capadino attends
an industrial - league softball game in rural Oregon and likes what he sees in Dottie, the catcher for a local dairy's team. Dottie turns down Capadino's offer,
happy with her simple farm life while waiting for her husband Bob (Bill Pullman) to come back from the war. Her sister and teammate, Kit (Lori Petty), however,
is desperate to get away and make something of herself. Capadino is not impressed by Kit's hitting performance, but agrees to take her along if she can change
Dottie's mind. Dottie agrees, but only for her sister's sake.
</item 8>

<item 9>
Female buddy film
A female buddy film is a type of buddy film in which the main characters are females, and the film's events center on their situations. The cast may is often
mainly female, depending on the plot. "The female buddy film is a recent trend in mainstream cinema. "Thelma & Louise" with its darker themes, remains one of
the most notable female buddy films to date and had a similar popular impact as "Butch Cassidy and the Sundance Kid" in the early 1990s. Similar films also
paved the way for onscreen female friendships such as that between Evelyn Couch and Ninny Threadgoode in "Fried Green Tomatoes". Other popular duos include
those in "Waiting to Exhale" and "Walking and Talking"."
</item 9>

<item 10>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 10>
=== END ITEM id=6ac45125ecd276a9 ===

=== ITEM id=78acca102bff2abe ===
Gold sentences and facts:
Sentence 0: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 0.0: Brazilians of at least partial African heritage make up a large percentage of the population.
  Fact 0.1: Few blacks have been elected as politicians.
  Fact 0.2: The city of Salvador, Bahia is 80% people of color.
  Fact 0.3: Voters have not elected a mayor of color in Salvador, Bahia.
  Fact 0.4: Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement.
  Fact 0.5: The Voting Rights Act of 1965 protected the franchise for minorities.
  Fact 0.6: Blacks in the South regained the power to vote for the first time since the turn of the 20th century.
  Fact 0.7: New Orleans elected its first black mayor in the 1970s.
  Fact 0.8: New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
Sentence 1: The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
  Fact 1.0: The Mother-in-Law Lounge is a live music venue, pub and shrine in New Orleans, Louisiana.
  Fact 1.1: The Mother-in-Law Lounge is dedicated to the memory of rhythm and blues singer Ernie K-Doe.
  Fact 1.2: The Mother-in-Law Lounge is at the downtown river corner of Claiborne Avenue and Columbus Street.
  Fact 1.3: The Mother-in-Law Lounge is in the 7th Ward of New Orleans.
  Fact 1.4: The exterior of the Mother-in-Law Lounge is decorated with colorful murals.
  Fact 1.5: The murals depict K-Doe and other prominent figures in New Orleans music.
  Fact 1.6: The murals especially depict people who collaborated with K-Doe.
Sentence 2: "Mother-in-Law" is a 1961 song recorded by Ernie K-Doe. It was a number-one hit in the U.S. on both the "Billboard" Hot 100 chart and the "Billboard" R&B chart. The song was written and produced by Allen Toussaint, who also played the piano solo. It was issued by Minit Records.
  Fact 2.0: 'Mother-in-Law' is a 1961 song recorded by Ernie K-Doe.
  Fact 2.1: 'Mother-in-Law' was a number-one hit in the U.S. on the Billboard Hot 100 chart.
  Fact 2.2: 'Mother-in-Law' was a number-one hit in the U.S. on the Billboard R&B chart.
  Fact 2.3: 'Mother-in-Law' was written and produced by Allen Toussaint.
  Fact 2.4: Allen Toussaint also played the piano solo on 'Mother-in-Law'.
  Fact 2.5: 'Mother-in-Law' was issued by Minit Records.

Retrieved items:
<item 1>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 1>

<item 2>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 2>

<item 3>
2016 London mayoral election
This was the first election to not feature either of the two previous holders of the office, Ken Livingstone and Boris Johnson, who had run against each other
in 2008 and 2012. Johnson, as incumbent mayor, had chosen not to stand for re-election for a third term in office, having been elected as the Conservative Party
MP for Uxbridge and South Ruislip at the 2015 general election. The campaign was dominated by the personal battle between Goldsmith and Khan, and their
contrasting class and ethnic backgrounds. Through his victory, Khan became the second Labour Party Mayor of London after Livingstone, and the first Muslim mayor
of a European Union capital city.
</item 3>

<item 4>
List of black Primetime Emmy Award winners and nominees
Primetime Emmy Award for Outstanding Supporting Actress in a Drama Series Year Name Show Status Milestone 1970 Gail Fisher Mannix Won First black actress to be
nominated in this category. First black actress to win in this category. 1971 Nominated 1972 Nominated 1973 Nominated Madge Sinclair Trapper John, M.D.
Nominated 1984 Nominated Alfre Woodard Hill Street Blues Won Second black actress to win in this category. 1985 Madge Sinclair Trapper John, M.D. Nominated 1991
Gabriel's Fire Won Third black actress to win in this category. 1992 Mary Alice I'll Fly Away Nominated 1993 Won Fourth black actress to win in this category.
</item 4>

<item 5>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 5>

<item 6>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 6>

<item 7>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 7>

<item 8>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 8>

<item 9>
Detroit
Beginning with its incorporation in 1802, Detroit has had a total of 74 mayors. Detroit's last mayor from the Republican Party was Louis Miriani, who served
from 1957 to 1962. In 1973, the city elected its first black mayor, Coleman Young. Despite development efforts, his combative style during his five terms in
office was not well received by many suburban residents. Mayor Dennis Archer, a former Michigan Supreme Court Justice, refocused the city's attention on
redevelopment with a plan to permit three casinos downtown. By 2008, three major casino resort hotels established operations in the city.
</item 9>

<item 10>
Mother-in-Law Lounge
The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It
is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful
murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
</item 10>
=== END ITEM id=78acca102bff2abe ===

=== ITEM id=b02bcd17af511668 ===
Gold sentences and facts:
Sentence 0: He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life, marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
  Fact 0.0: Manfredi made significant career progress through the court of King Vajiravudh.
  Fact 0.1: Manfredi left government office to work privately as the country was going through political change which abolished absolute monarchy and decreased government employment of foreigners.
  Fact 0.2: By adopting a Thai identity and way of life, marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture.
  Fact 0.3: Manfredi later became a lecturer at Chulalongkorn University.
  Fact 0.4: Manfredi's works include various royal residences and public institutions.
  Fact 0.5: Manfredi's works ranged in style from Venetian Gothic to modernist.
  Fact 0.6: Manfredi's works incorporated Thai traditional styles as well.
  Fact 0.7: Manfredi contributed to much of Bangkok's architectural heritage.
  Fact 0.8: No complete records of Manfredi's works were kept.
Sentence 1: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 1.0: Bang Bon (Thai: บางบอน) is one of the 50 districts (khet) of Bangkok, Thailand.
  Fact 1.1: Bang Bon's neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok.
  Fact 1.2: Bang Bon's neighbours also include Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province.
  Fact 1.3: Bang Bon's neighbours also include Nong Khaem District of Bangkok.
Sentence 2: The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
  Fact 2.0: The official policy of the U.S. Government is that Thailand was not an ally of the Axis.
  Fact 2.1: The official policy of the U.S. Government is that the United States was not at war with Thailand.
  Fact 2.2: The policy of the U.S. Government since 1945 has been to treat Thailand not as a former enemy, but as a country forced into certain actions by Japanese blackmail before being occupied by Japanese troops.
  Fact 2.3: Thailand has been treated by the United States in the same way as Axis-occupied countries Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.

Retrieved items:
<item 1>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 1>

<item 2>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 2>

<item 3>
United States Army
The United States joined World War II in December 1941 after the Japanese attack on Pearl Harbor. On the European front, U.S. Army troops formed a significant
portion of the forces that captured North Africa and Sicily, and later fought in Italy. On D-Day, June 6, 1944, and in the subsequent liberation of Europe and
defeat of Nazi Germany, millions of U.S. Army troops played a central role. In the Pacific War, U.S. Army soldiers participated alongside the United States
Marine Corps in capturing the Pacific Islands from Japanese control. Following the Axis surrenders in May (Germany) and August (Japan) of 1945, army troops were
deployed to Japan and Germany to occupy the two defeated nations. Two years after World War II, the Army Air Forces separated from the army to become the United
States Air Force in September 1947 after decades of attempting to separate. Also, in 1948, the army was desegregated by order of President Harry S. Truman.
</item 3>

<item 4>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned
to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S.
Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States,
bringing the United States fully into World War II.
</item 4>

<item 5>
Events leading to the attack on Pearl Harbor
Beginning in 1938, the U.S. adopted a succession of increasingly restrictive trade restrictions with Japan. This included terminating its 1911 commercial treaty
with Japan in 1939, further tightened by the Export Control Act of 1940. These efforts failed to deter Japan from continuing its war in China, or from signing
the Tripartite Pact in 1940 with Nazi Germany and Fascist Italy, officially forming the Axis Powers.
</item 5>

<item 6>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 6>

<item 7>
Pacific War
By 1937, Japan controlled Manchuria and was ready to move deeper into China. The Marco Polo Bridge Incident on 7 July 1937 provoked full-scale war between China
and Japan. The Nationalist and Communist Chinese suspended their civil war to form a nominal alliance against Japan, and the Soviet Union quickly lent support
by providing large amount of materiel to Chinese troops. In August 1937, Generalissimo Chiang Kai-shek deployed his best army to fight about 300,000 Japanese
troops in Shanghai, but, after three months of fighting, Shanghai fell. The Japanese continued to push the Chinese forces back, capturing the capital Nanking in
December 1937 and committed which was known as Nanking Massacre. In March 1938, Nationalist forces won their first victory at Taierzhuang. but then the city of
Xuzhou was taken by Japanese in May. In June 1938, Japan deployed about 350,000 troops to invade Wuhan and captured it in October. The Japanese achieved major
military victories, but world opinion—in particular in the United States—condemned Japan, especially after the Panay Incident.
</item 7>

<item 8>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 8>

<item 9>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message to the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high - security level
assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the
U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United
States, bringing the United States fully into World War II.
</item 9>

<item 10>
Pacific War
In September 1940, Japan decided to cut China's only land line to the outside world by seizing Indochina, which was controlled at the time by Vichy France.
Japanese forces broke their agreement with the Vichy administration and fighting broke out, ending in a Japanese victory. On 27 September Japan signed a
military alliance with Germany and Italy, becoming one of the three Axis Powers. In practice, there was little coordination between Japan and Germany until
1944, by which time the U.S. was deciphering their secret diplomatic correspondence.
</item 10>
=== END ITEM id=b02bcd17af511668 ===

=== ITEM id=5ca044079032ffaa ===
Gold sentences and facts:
Sentence 0: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 0.0: Bang Bon is one of the 50 districts (khet) of Bangkok, Thailand.
  Fact 0.1: Bang Bon's neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok.
  Fact 0.2: Bang Bon's neighbours, clockwise from north, include Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province.
  Fact 0.3: Bang Bon's neighbours, clockwise from north, include Nong Khaem District of Bangkok.
Sentence 1: Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V (Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
  Fact 1.0: Siddhi Savetsila was born in Bangkok.
  Fact 1.1: Siddhi Savetsila comes from an aristocratic background.
  Fact 1.2: Siddhi Savetsila's father was a high-ranking official in the royal government.
  Fact 1.3: Siddhi Savetsila's paternal grandfather was Henry Alabaster.
  Fact 1.4: Henry Alabaster was the British consul in Siam during the reign of King Rama IV (Mongkut).
  Fact 1.5: Henry Alabaster later served as an advisor to King Rama V (Chulalongkorn).
  Fact 1.6: Siddhi Savetsila's mother was an offspring of the influential Bunnag family.
  Fact 1.7: Siddhi Savetsila's mother was the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut).
  Fact 1.8: Siddhi Savetsila is a direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
Sentence 2: Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
  Fact 2.0: Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh.
  Fact 2.1: The bulldozing and landscaping by 20th Century Fox was done to make the beach more "paradise-like".
  Fact 2.2: The production altered some sand dunes.
  Fact 2.3: The production cleared some coconut trees and grass to widen the beach.
  Fact 2.4: Fox set aside a fund to reconstruct and return the beach to its natural state.
  Fact 2.5: Lawsuits were filed by environmentalists over the damage to the ecosystem.
  Fact 2.6: Environmentalists believed the damage to the ecosystem was permanent.
  Fact 2.7: Environmentalists believed restoration attempts had failed.
  Fact 2.8: After shooting, there was a clear flat area at one end of the beach created artificially.
  Fact 2.9: The artificial flat area had an odd layout of trees which was never rectified.
  Fact 2.10: The entire beach area remained damaged from its original state until the tsunami of 2004.

Retrieved items:
<item 1>
Stinson Beach, California
Stinson Beach is a census-designated place in Marin County, California, on the west coast of the United States. Stinson Beach is located east-southeast of
Bolinas, at an elevation of 26 feet (8 m). The population of the Stinson Beach CDP (census-designated place) was 632 at the 2010 census.
</item 1>

<item 2>
Mike and Dave Need Wedding Dates
Principal photography began on May 25, 2015, and lasted through August 13, 2015. On June 2, the main cast began filming in Oahu, Hawaii. On June 3, Efron was
spotted filming. On June 11, Kendrick was spotted filming. On June 12, Efron and DeVine were filming on a Hawaiian beach. On June 15, Efron was on set with
DeVine. On June 16, more filming occurred involving the film's main characters.
</item 2>

<item 3>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 3>

<item 4>
Whihala Beach County Park
Whihala Beach County Park is a park in Whiting, Indiana, United States, located at 1561 Park Rd. It is a public beach with available life guards. The beach was
previously named Whiting Beach.
</item 4>

<item 5>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 5>

<item 6>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 6>

<item 7>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 7>

<item 8>
Beach City, Ohio
Beach City is a village in Stark County, Ohio, United States. The population was 1,033 at the 2010 census. It is part of the Canton-Massillon, OH Metropolitan
Statistical Area.
</item 8>

<item 9>
Devara Naadalli
Devara Naadalli (, "In God's Own Country") is a 2016 Indian Kannada language political thriller film written and directed by B. Suresha, inspired by an article
that appeared on "The Times of India" in 1998, of an incident that occurred in a town in coastal Karnataka. It features an ensemble cast of Prakash Raj, Achyuth
Kumar, Mandya Ramesh and Sihi Kahi Chandru.
</item 9>

<item 10>
Chitti Gatti
Chitti Gatti is a hamlet located in Gandhian (village) of Inayatabad union council, of Mansehra area, of Hazara, Khyber-Pakhtunkhwa, Pakistan. Since early
times, it is especially notable for two Hindu festivals which occur on 6th Phagan and on 1st Baisakh, as mentioned by an early Settlement Report;, dedicated to
the worship of the deity Shiva. The present old Shiva Temple here on this site, which has been recently restored, was originally constructed by a Raja of Jammu
in the 1830s as an act of devotion. According to the latest archaeological research, there were probably earlier Hindu temples on this same site, but the
ancient "Shiva Lingam" (or "Ling") inside the temple's precincts is truly ancient and at least 2000 years old. The temple and "Lingam" still attract many Hindu
pilgrims and tourists each year, especially at the time of the annual "Maha Shivratri' festival.
</item 10>

<item 11>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 11>

<item 12>
Fatal Bond
Fatal Bond is a 1991 Australian erotic thriller film, directed by Vince Monton, starring Linda Blair and Jerome Ehlers. It was filmed in the Northern Beaches
area of Sydney, Australia, including Narrabeen Caravan Park.
</item 12>

<item 13>
Siddhi Savetsila
Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal
grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V
(Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a
direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
</item 13>

<item 14>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 14>

<item 15>
Rahateshwar
Rahateshwar is a village in the Devgad Taluka of the Sindhudurg district in the state of Maharashtra, India. The village is situated on the bank of a creek of
the Arabian Sea and is the location of a temple dedicated to the Hindu deity Lord Shiva. It belongs to konkan division. Rahateshwar village is best known for
its Alphonso mangoes and Cashew nuts.
</item 15>

<item 16>
Marichjhanpi
Marichjhanpi is an island set in the mangrove forests of the Sundarbans in West Bengal, India. It is mostly remembered today for the incident in 1979 when the
newly elected Communist Party of India (Marxist) government of West Bengal forcibly evicted thousands of Bengali refugees who had settled on the island. The
government's actions resulted in the deaths of many refugees; although the exact number is unknown, researchers believe that at least several hundred people
died from police brutality, disease and starvation. The Marichjhanpi massacre forms the backdrop of Amitav Ghosh's novel, "The Hungry Tide."
</item 16>

<item 17>
Hamaar Sautan Hamaar Saheli
Hamaar Sautan Hamaar Saheli follows the journey of two women in rural North India. Chanda is a lively tribal girl who is forcefully married off by her alcoholic
father to the elder, womanizing Thakur Nirbhay Singh. After marriage, Chanda discovers that Nirbhay is already married to the docile and submissive Asha. This
is a story of how the two women unite to fight against the man who has deceived them both.
</item 17>

<item 18>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 18>

<item 19>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 19>

<item 20>
Sabaka
Sabaka is a 1954 American adventure film written, directed and co-produced by Frank Ferrin that was shot on location in India. Ferrin also produced and directed
the television show "Andy's Gang" where Nino Marcel as Gunga Ram's series of Indian adventures appeared on the show. The film was originally released as The
Hindu in 1953.
</item 20>

<item 21>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 21>

<item 22>
Planet of the Apes (1968 film)
Filming began on May 21, 1967, and ended on August 10, 1967. Most of the early scenes of a desert - like terrain were shot in northern Arizona near the Grand
Canyon, the Colorado River, Lake Powell, Glen Canyon and other locations near Page, Arizona Most scenes of the ape village, interiors and exteriors, were filmed
on the Fox Ranch in Malibu Creek State Park, northwest of Los Angeles, essentially the backlot of 20th Century Fox. The concluding beach scenes were filmed on a
stretch of California seacoast between Malibu and Oxnard with cliffs that towered 130 feet above the shore. Reaching the beach on foot was virtually impossible,
so cast, crew, film equipment, and even horses had to be lowered in by helicopter. The home movies of Roddy McDowall (on YouTube) show makeup, the Ape Village
set and the beach site / set - a wooden ramp was built around the point from Westward Beach to Pirates Cove for access to the beach set.
</item 22>

<item 23>
Woman on the Beach
Woman on the Beach is the seventh feature film by South Korean director Hong Sang-soo, and was released in 2006.
</item 23>

<item 24>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 24>

<item 25>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 25>

<item 26>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 26>

<item 27>
Sunset Beach, Oregon
Sunset Beach is a small unincorporated community located between the cities of Seaside and Warrenton in Clatsop County, Oregon, United States. Sunset Beach is
located between U.S. Route 101, Neacoxie Lake and the Pacific Ocean. It serves as the northernmost access to the resort community of Surf Pines, and provides
motor vehicle beach access. The "Fort to Sea Trail", which follows the route used by the Lewis and Clark Expedition when hiking from Fort Clatsop to the Pacific
Ocean, ends at the beach access. A beach of the same name is west of the community.
</item 27>

<item 28>
Garden City, South Carolina
Garden City, sometimes known as Garden City Beach, is a census-designated place (CDP) in Horry County, South Carolina, United States. The population was 9,209
at the 2010 census. Garden City Beach is located directly south of Surfside Beach. The developed part of the beach extends south beyond the limits of the Garden
City CDP, into Georgetown County, and ends on a peninsula at the mouth of Murrells Inlet.
</item 28>

<item 29>
Ira Madiyama
"Ira Madiyama (August Sun)" is set in Sri Lanka during the mid-1990s and tells three simultaneous stories against the backdrop of the country's savage civil war
(1983 – 2009).
</item 29>

<item 30>
Avani, Kolar
Avani is a small village in Mulabaagilu taluk, Kolara district in Karnataka, India, about ten miles from Kolar Gold Fields. The village is located at 32 km from
Kolara, the district centre and 13 km from Mulabaagilu, the Taluk headquarters. It is a popular location for rock climbing.
</item 30>

<item 31>
Journey 2: The Mysterious Island
Vanessa Hudgens as Kailani Laguatan Gabato's daughter whom Sean falls in love with and who is part of the father - daughter tour guide team.
</item 31>

<item 32>
Sarahan
Sarahan is a small village in Himachal Pradesh of India. It is the site of the Bhimakali Temple, originally known as Bhimadevi Temple (Bhīmā Kālī), dedicated to
the mother goddess Bhimakali, presiding deity of the rulers of the former Bushahr State. The temple is situated about 170 kilometres from Shimla and is one of
51 Shakti Peethas. The village is known as the "gateway of Kinnaur" it being near the old Indo-Tibetan Road. Seven kilometers below (17 km by road) Sarahan is
the river Satluj. Sarahan is identified with the Shonitpur mentioned in Puranas.
</item 32>

<item 33>
Richard M. Siddoway
Richard M. Siddoway (born 1940) was a member of the Utah House of Representatives. Siddoway is also the author of several books including the "New York Times"
bestseller "The Christmas Wish".
</item 33>

<item 34>
Edisto Beach State Park
Edisto Beach State Park is located on the coast of South Carolina, 50 miles south of Charleston, near the town of Edisto Beach in Colleton County.
</item 34>

<item 35>
Ex on the Beach (British series 7)
The seventh series of Ex on the Beach, a British television programme is expected to begin on 20 June 2017 on MTV. The series was confirmed on 26 February 2017.
The group of cast for this series include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island contestants Max Morley and Josh Ritchie, as well as
Beauty School Cop Outs cast member Savannah Kemplay. Star of series five David Hawley also featured in this series. Marty and Josh had also previously appeared
in the third and sixth series of the show respectively.
</item 35>

<item 36>
Kuramo Beach
Kuramo Beach is a sandy beach in Lagos, Nigeria, located at the south side of Victoria Island, just east of Bar Beach and south of the Kuramo Waters lagoon. It
was the location of numerous illegal shanties and cabins, some of them being used for music entertainment, bars and prostitution. In August 2012, a surge of the
Atlantic Ocean hit Kuramo Beach, destroying some of these shacks and killing 16 people. The next day government authorities evacuated the area, demolished the
remaining shacks and began to refill the sand.
</item 36>

<item 37>
Muscle Beach Party
Muscle Beach Party (1964) is the second of seven beach party films produced by American International Pictures. It stars Frankie Avalon and Annette Funicello
and was directed by William Asher, who also directed four other films in this series.
</item 37>

<item 38>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 38>

<item 39>
Devil's Slide (California)
Devil's Slide is a coastal promontory in California, United States. It lies on the San Mateo County coast between Pacifica and Montara.
</item 39>

<item 40>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 40>

<item 41>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 41>

<item 42>
Shakespeare Wallah
Shakespeare Wallah is a 1965 Merchant Ivory Productions film. The story and screenplay are by Ruth Prawer Jhabvala, about a travelling family theatre troupe of
English actors in India, who perform Shakespeare plays in towns across India, amidst a dwindling demand for their work and the rise of Bollywood. Madhur Jaffrey
won the Silver Bear for Best Actress at the 15th Berlin International Film Festival for her performance. The music was composed by Satyajit Ray.
</item 42>

<item 43>
Point Addis Marine National Park
The Point Addis Marine National Park is a protected marine national park located near Anglesea on the Surf Coast region of Victoria, Australia. The marine park
extends along of coastline east of Anglesea, around Point Addis to the eastern end of Bells Beach and offshore to the limit of Victorian waters.
</item 43>

<item 44>
Ski Party
Ski Party is a 1965 American sex comedy film directed by Alan Rafkin and starring Frankie Avalon and Dwayne Hickman. It was released by American International
Pictures (AIP). "Ski Party" is considered as a beach party film spin-off, with a change of setting from the beach to the ski slopes – although the final scene
places everyone back at the beach.
</item 44>

<item 45>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 45>

<item 46>
Woodland Beach, Delaware
Woodland Beach is an unincorporated community in Kent County, Delaware, United States. Woodland Beach is along the Delaware Bay east of Smyrna at the eastern
terminus of Delaware Route 6. The Woodland Beach Wildlife Area is located in Woodland Beach.
</item 46>

<item 47>
Sylvan Beach Union Chapel
Sylvan Beach Union Chapel is a historic interdenominational church building located at Sylvan Beach in Oneida County, New York. It opened on July 3, 1887 and
worship services have been held there every summer since then. The film "The Sterile Cuckoo" starring Liza Minnelli was shot in part at the church.
</item 47>

<item 48>
Beach Spike
Beach Spike ("Yit long kau oi jin" 熱浪球愛戰) is a 2011 Hong Kong film directed by Tony Tang. The film involves a female beach volleyball teams with martial arts
skills. It has a proposed cast of veteran actors Bolo Yeung and Ronald Cheng along with the female leads of Theresa Fu, Chrissie Chau, Phoenix Chou and Ankie
Beilke.
</item 48>

<item 49>
The Beaches of Agnès
The Beaches of Agnès () is a 2008 French documentary film directed by Agnès Varda. The film is an autobiographical essay where Varda revisits places from her
past, reminisces about life and celebrates her 80th birthday on camera. Varda said it would most likely be her last film, but released the documentary Faces
Places a decade later.
</item 49>

<item 50>
Blue Hawaii
Presley arrived in Hawaii on March 18, 1961, to prepare for a charity concert that he was performing on March 25 to raise funds for the Arizona Memorial at
Pearl Harbor. He arrived at the recording studio on March 21 to start the recording of the film's soundtrack. Three weeks later, location filming had finished,
including scenes at Waikiki Beach, Diamond Head, Mount Tantalus, and Hanauma Bay, a volcanic crater that is open to the sea, near the bedroom community of
Hawaii Kai, a few miles away from Waikiki. Following location filming, the crew returned to the Paramount lot to finish other scenes for the film. Presley would
relax during filming by giving karate demonstrations with his friend and employee, Red West, which resulted in Presley's fingers becoming bruised and swollen.
Wallis warned the female stars of the film to avoid parties hosted by Presley because they were turning up for shooting looking tired.
</item 50>
=== END ITEM id=5ca044079032ffaa ===
