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

=== ITEM id=5dc1a7c869c320d5 ===
Gold sentences and facts:
Sentence 0: While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
  Fact 0.0: While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists.
  Fact 0.1: Throughout this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become successful thanks to a ballad heavy sound.
  Fact 0.2: Some hot AC and modern rock artists have crossed over into each other.
  Fact 0.3: Soft AC has crossed with country music in this decade.
  Fact 0.4: Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
Sentence 1: All That Echoes is the sixth studio album by American singer-songwriter Josh Groban, produced by Rob Cavallo. The album debuted at number one on the "Billboard" 200, selling 145,000 copies in its first week. The album has sold 532,000 copies in the United States as of April 2015.
  Fact 1.0: All That Echoes is the sixth studio album by American singer-songwriter Josh Groban.
  Fact 1.1: All That Echoes was produced by Rob Cavallo.
  Fact 1.2: All That Echoes debuted at number one on the Billboard 200.
  Fact 1.3: All That Echoes sold 145,000 copies in its first week.
  Fact 1.4: All That Echoes has sold 532,000 copies in the United States as of April 2015.

Retrieved items:
<item 1>
All That Echoes
All That Echoes is the sixth studio album by American singer-songwriter Josh Groban, produced by Rob Cavallo. The album debuted at number one on the "Billboard"
200, selling 145,000 copies in its first week. The album has sold 532,000 copies in the United States as of April 2015.
</item 1>

<item 2>
Adult contemporary music
While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout
this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become
successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with
country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
</item 2>

<item 3>
Adult contemporary music
AC radio stations may play mainstream music, but they will exclude hip hop, dance tracks, hard rock, and some forms of teen pop, as they are less popular
amongst the target demographic of these radio stations, which is intended for an adult audience. AC radio often targets the 25–44 age group, the demographic
that has received the most attention from advertisers since the 1960s. A common practice in recent years is that many adult contemporary stations play less
newer music because they also give ample airtime to hits of the past, so the de-emphasis on new songs slows the progression of the AC chart.
</item 3>

<item 4>
Adult contemporary music
One big impetus for the development of the AC radio format was that, when rock and roll music first became popular in the mid-1950s, many more conservative
radio stations wanted to continue to play current hit songs while shying away from rock. These middle of the road (or "MOR") stations also frequently included
older, pre-rock-era adult standards and big band titles to further appeal to adult listeners who had grown up with those songs.
</item 4>

<item 5>
Adult contemporary music
Artists contributing to this format include mainly soft rock/pop singers such as, Andy Williams, Johnny Mathis, Nana Mouskouri, Celine Dion, Julio Iglesias,
Frank Sinatra, Barry Manilow, Engelbert Humperdinck, and Marc Anthony.
</item 5>

<item 6>
Adult contemporary music
In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger
resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth
jazz and soft AC stations.
</item 6>

<item 7>
Adult contemporary music
A notable pattern that developed during the 2000s and 2010s has been for certain pop songs to have lengthy runs on AC charts, even after the songs have fallen
off the Hot 100. Adrian Moreira, senior vice president for adult music for RCA Music Group, said, "We've seen a fairly tidal shift in what AC will play". Rather
than emphasizing older songs, adult contemporary was playing many of the same songs as top 40 and adult top 40, but only after the hits had become established.
An article on MTV's website by Corey Moss describes this trend: "In other words, AC stations are where pop songs go to die a very long death. Or, to optimists,
to get a second life."
</item 7>

<item 8>
Adult contemporary music
Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and
the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned
WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as
Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground
listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully
monetize the format and provide the foundation for financial success enjoyed to this day
</item 8>

<item 9>
Adult contemporary music
Another format, rhythmic AC, in addition to playing all the popular hot and soft AC music, past and present, places a heavy emphasis on disco as well as 1980s
and 1990s dance hits, such as those by Amber, C&C Music Factory and Black Box, and includes dance remixes of pop songs, such as the Soul Solution mix of Toni
Braxton's "Unbreak My Heart".
</item 9>

<item 10>
Airplay (band)
Airplay was a short-lived American band, formed by David Foster and Jay Graydon. The band released a self-titled album in 1980, containing "Nothin' You Can Do
About It" (originally recorded by The Manhattan Transfer) and a cover of the Earth, Wind & Fire hit "After the Love Has Gone", written by Foster and Graydon
with Bill Champlin.
</item 10>
=== END ITEM id=5dc1a7c869c320d5 ===

=== ITEM id=34077625cfa9d046 ===
Gold sentences and facts:
Sentence 0: The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks declined over a decade.
  Fact 0.0: The city's population in 2010 was 44% white (33.3% non-Hispanic white).
  Fact 0.1: The city's population in 2010 was 25.5% black (23% non-Hispanic black).
  Fact 0.2: The city's population in 2010 was 0.7% Native American.
  Fact 0.3: The city's population in 2010 was 12.7% Asian.
  Fact 0.4: Hispanics of any race represented 28.6% of the city's population.
  Fact 0.5: Asians were the fastest-growing segment of the city's population between 2000 and 2010.
  Fact 0.6: The non-Hispanic white population of the city declined 3 percent between 2000 and 2010, the smallest recorded decline in decades.
  Fact 0.7: For the first time since the Civil War, the number of blacks in the city declined over a decade.
Sentence 1: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 1.0: The discography of Shawty Lo is the discography of an American hip hop recording artist from Atlanta, Georgia.
  Fact 1.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 1.2: The discography of Shawty Lo consists of one studio album.
  Fact 1.3: The discography of Shawty Lo consists of one posthumous album.
  Fact 1.4: The discography of Shawty Lo consists of 15 mixtapes.
  Fact 1.5: The discography of Shawty Lo consists of 20 singles, including 12 as a featured artist.
Sentence 2: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 2.0: In 1864, as feared by Jeremy F. Gilmer, Atlanta became the target of a major Union invasion.
  Fact 2.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 2.2: The battles fought in the area now covered by metropolitan Atlanta included the Battle of Peachtree Creek, the Battle of Atlanta, the Battle of Ezra Church and the Battle of Jonesboro.
  Fact 2.3: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 2.4: Hood evacuated Atlanta after a five-week siege mounted by Union Gen. William Sherman.
  Fact 2.5: Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 3: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 3.0: "Dunn Dunn" was produced by Born Immaculate and DJ Pooh.
  Fact 3.1: "Dunn Dunn" is the second single from Shawty Lo's debut solo album, "Units in the City".
  Fact 3.2: Part of Shawty Lo's third single, "Foolish," is played at the end of "Dunn Dunn".
  Fact 3.3: At the end of the "Dunn Dunn" video, "to be continued" is seen on the screen.

Retrieved items:
<item 1>
New York (state)
Both the Dutch and the British imported African slaves as laborers to the city and colony; New York had the second - highest population of slaves after
Charleston, South Carolina. Slavery was extensive in New York City and some agricultural areas. The state passed a law for the gradual abolition of slavery soon
after the Revolutionary War, but the last slave in New York was not freed until 1827.
</item 1>

<item 2>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 2>

<item 3>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 3>

<item 4>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 4>

<item 5>
New York City
New York grew in importance as a trading port while under British rule in the early 1700s. It also became a center of slavery, with 42% of households holding
slaves by 1730, more than any other city other than Charleston, South Carolina. Most slaveholders held a few or several domestic slaves, but others hired them
out to work at labor. Slavery became integrally tied to New York's economy through the labor of slaves throughout the port, and the banks and shipping tied to
the South. Discovery of the African Burying Ground in the 1990s, during construction of a new federal courthouse near Foley Square, revealed that tens of
thousands of Africans had been buried in the area in the colonial years.
</item 5>

<item 6>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 6>

<item 7>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 7>

<item 8>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 8>

<item 9>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 9>

<item 10>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 10>
=== END ITEM id=34077625cfa9d046 ===

=== ITEM id=c6bf595ae831a084 ===
Gold sentences and facts:
Sentence 0: Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show. MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
  Fact 0.0: Mila Kunis voices Meg Griffin.
  Fact 0.1: Kunis won the role after auditions and a slight rewrite of the character.
  Fact 0.2: Kunis won the role in part due to her performance on That '70s Show.
  Fact 0.3: MacFarlane called Kunis back after her first audition and instructed her to speak slower.
  Fact 0.4: MacFarlane told Kunis to come back another time and enunciate more.
  Fact 0.5: Kunis claimed she had it under control, and MacFarlane hired her.
  Fact 0.6: Kunis described Meg Griffin as 'the scapegoat'.
  Fact 0.7: Kunis said Meg Griffin gets picked on a lot.
  Fact 0.8: Kunis said Meg Griffin is funny in being picked on.
  Fact 0.9: Kunis said Meg Griffin is like the middle child.
  Fact 0.10: Kunis said Meg Griffin is constantly in the state of being an awkward 14-year-old going through puberty.
  Fact 0.11: Kunis said Meg Griffin is in a perpetual mode of humiliation.
  Fact 0.12: Kunis said being Meg Griffin is fun.
Sentence 1: Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano (ex-fiancé) Nationality American
  Fact 1.0: Meg Griffin is a Family Guy character.
  Fact 1.1: Meg Griffin first appeared in 1998 in the Pilot Pitch of Family Guy (Early version).
  Fact 1.2: Meg Griffin first appeared in 'Death Has a Shadow' (Official version).
  Fact 1.3: Seth MacFarlane created Meg Griffin.
  Fact 1.4: Lacey Chabert voiced Meg Griffin in 1999–2000, 2011, and 2012.
  Fact 1.5: Mila Kunis has voiced Meg Griffin from 1999 to the present.
  Fact 1.6: Tara Strong provided the singing voice of Meg Griffin.
  Fact 1.7: Meg Griffin's occupation is high school student.
  Fact 1.8: Meg Griffin's father is Peter Griffin.
  Fact 1.9: Meg Griffin's mother is Lois Griffin.
  Fact 1.10: Meg Griffin's brothers include Chris Griffin and Stewie Griffin.
  Fact 1.11: Meg Griffin's family includes Brian Griffin, a dog.
  Fact 1.12: Meg Griffin's ex-fiancé is Dr. Michael Milano.
  Fact 1.13: Meg Griffin's nationality is American.

Retrieved items:
<item 1>
List of Family Guy cast members
Lacey Chabert voiced Meg for the first production season (14 episodes), but, because of a contractual agreement, was never credited. Chabert left the series due
to time constraints with her acting role in Party of Five, as well as schoolwork. Norm Macdonald voiced the character of Death in a second season episode of
Family Guy. He was subsequently replaced by Adam Carolla in all other appearances. Jon Cryer originally voiced Kevin Swanson in his first appearance, before the
role was passed temporarily onto Seth MacFarlane. The character was written out of the series for several years, with Scott Grimes taking over the voice when
the character returned. Fairuza Balk was the original voice of high school bully Connie D'Amico until Lisa Wilhoit took over the character in the third season.
</item 1>

<item 2>
Meg Griffin
Meg made her first appearance on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by
Lacey Chabert during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in Yug Ylimaf and Back to the
Pilot.
</item 2>

<item 3>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 3>

<item 4>
Family Guy (season 7)
Family Guy's seventh season first aired on the Fox network in sixteen episodes from September 28, 2008 to May 17, 2009 before being released as two DVD box sets
and syndicated. The animated television series follows the dysfunctional Griffin family (father Peter, mother Lois, daughter Meg, son Chris, baby Stewie and
their anthropomorphic dog Brian), who reside in the town of Quahog. The show features the voices of series creator Seth MacFarlane, Alex Borstein, Seth Green,
and Mila Kunis in the roles of the Griffin family. The executive producers for the seventh season were MacFarlane, Danny Smith, David Goodman and Chris
Sheridan. Goodman and Sheridan served as showrunners for season seven.
</item 4>

<item 5>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 5>

<item 6>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 6>

<item 7>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 7>

<item 8>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 8>

<item 9>
Meg Griffin
Meg debuted on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by Lacey Chabert
during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in`` Yug Ylimaf'' and ``Back to the Pilot ''.
</item 9>

<item 10>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 10>
=== END ITEM id=c6bf595ae831a084 ===

=== ITEM id=b40ed3eef0ed5227 ===
Gold sentences and facts:
Sentence 0: Guangling District () is one of three districts of Yangzhou, Jiangsu province, China. The district includes the eastern half of Yangzhou's main urban area (including Yangzhou's historic center within the former city wall), and the city's eastern suburbs. The other half of the city's main urban area is in Hanjiang District.
  Fact 0.0: Guangling District is one of three districts of Yangzhou, Jiangsu province, China.
  Fact 0.1: Guangling District includes the eastern half of Yangzhou's main urban area.
  Fact 0.2: Guangling District includes Yangzhou's historic center within the former city wall.
  Fact 0.3: Guangling District includes the city's eastern suburbs.
  Fact 0.4: The other half of the city's main urban area is in Hanjiang District.
Sentence 1: Pfrang Association (also known as Pfrang) is a charitable organization based in Nanjing, China which raises money to assist with the education of children in the poor and rural regions of Jiangsu Province. Its aim is to help overcome social inequality and as a result break the cycle of lack of education, poverty, and crime.
  Fact 1.0: Pfrang Association, also known as Pfrang, is a charitable organization based in Nanjing, China.
  Fact 1.1: Pfrang Association raises money to assist with the education of children in the poor and rural regions of Jiangsu Province.
  Fact 1.2: Pfrang Association's aim is to help overcome social inequality.
  Fact 1.3: Pfrang Association's aim is to break the cycle of lack of education, poverty, and crime.
Sentence 2: Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to early Tang.
  Fact 2.0: Archaeological discovery shows that 'Nanjing Man' lived more than 500 thousand years ago.
  Fact 2.1: Zun, a kind of wine vessel, was found to exist in the Beiyinyangying culture of Nanjing about 5000 years ago.
  Fact 2.2: In the late Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state.
  Fact 2.3: According to some historians, the first stop of Taibo was in the Nanjing area, based on discoveries in Taowu and Hushu culture.
  Fact 2.4: According to legend, Fuchai, King of the State of Wu, founded a fort named Yecheng in today's Nanjing area in 495 BC.
  Fact 2.5: In 473 BC, the State of Yue conquered Wu.
  Fact 2.6: The State of Yue constructed the fort of Yuecheng on the outskirts of the present-day Zhonghua Gate.
  Fact 2.7: In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi in the western part of present-day Nanjing.
  Fact 2.8: Jinling Yi was renamed Moling during the reign of Qin Shi Huang.
  Fact 2.9: The city experienced destruction and renewal many times since then.
  Fact 2.10: The area was successively part of Kuaiji, Zhang and Danyang prefectures in the Qin and Han dynasties.
  Fact 2.11: The area was part of the Yangzhou region, which was established as one of the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in the Han dynasty (106 BC).
  Fact 2.12: Nanjing was later the capital city of Danyang Prefecture.
  Fact 2.13: Nanjing had been the capital city of Yangzhou for about 400 years, from late Han to early Tang.

Retrieved items:
<item 1>
Pangi Territory
Pangi Territory is an administrative area in Maniema Province of the Democratic Republic of the Congo. The headquarters is the town of Pangi.
</item 1>

<item 2>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 2>

<item 3>
History of Beijing
From 1279 onward, with the exception of two interludes from 1368 to 1420 and 1928 to 1949, Beijing would remain as China's capital, serving as the seat of power
for the Ming dynasty (1421 -- 1644), the Manchu - led Qing dynasty (1644 -- 1912), the early Republic of China (1912 -- 1928) and now the People's Republic of
China (1949 -- present).
</item 3>

<item 4>
Guangling District
Guangling District () is one of three districts of Yangzhou, Jiangsu province, China. The district includes the eastern half of Yangzhou's main urban area
(including Yangzhou's historic center within the former city wall), and the city's eastern suburbs. The other half of the city's main urban area is in Hanjiang
District.
</item 4>

<item 5>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 5>

<item 6>
Pfrang Association
Pfrang Association (also known as Pfrang) is a charitable organization based in Nanjing, China which raises money to assist with the education of children in
the poor and rural regions of Jiangsu Province. Its aim is to help overcome social inequality and as a result break the cycle of lack of education, poverty, and
crime.
</item 6>

<item 7>
History of Beijing
The city of Beijing has a long and rich history that dates back over 3,000 years. Prior to the unification of China by the First Emperor in 221 BC, Beijing had
been for centuries the capital of the ancient states of Ji and Yan. During the first millennia of imperial rule, Beijing was a provincial city in northern
China. Its stature grew in the 10th to the 13th centuries when the nomadic Khitan and forest - dwelling Jurchen peoples from beyond the Great Wall expanded
southward and made the city a capital of their dynasties, the Liao and Jin. When Kublai Khan made Dadu the capital of the Mongol - led Yuan dynasty (1279 --
1368), all of China was ruled from Beijing for the first time.
</item 7>

<item 8>
Nanjing
Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in
Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in
Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to
early Tang.
</item 8>

<item 9>
Nanjing
Both the Qing viceroy and the Taiping king resided in buildings that would later be known as the Presidential Palace. When Qing forces led by Zeng Guofan retook
the city in 1864, a massive slaughter occurred in the city with over 100,000 estimated to have committed suicide or fought to the death. Since the Taiping
Rebellion began, Qing forces allowed no rebels speaking its dialect to surrender. This policy of mass murder of civilians occurred in Nanjing.
</item 9>

<item 10>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 10>
=== END ITEM id=b40ed3eef0ed5227 ===
