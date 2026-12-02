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

=== ITEM id=a129e8c7d95231f6 ===
Gold sentences and facts:
Sentence 0: Published Serialized in The National Era for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company .
  Fact 0.0: Uncle Tom's Cabin was serialized in The National Era for ten months.
  Fact 0.1: The serialization of Uncle Tom's Cabin in The National Era began with the June 5, 1851 issue.
  Fact 0.2: Uncle Tom's Cabin was published as a book in two volumes on March 20, 1852.
  Fact 0.3: The book edition of Uncle Tom's Cabin was published by John P. Jewett and Company.
Sentence 1: Uncle Tom 's Cabin first appeared as a 40 - week serial in The National Era , an abolitionist periodical , starting with the June 5 , 1851 , issue . It was originally intended as a shorter narrative that would run for only a few weeks . Stowe expanded the story significantly , however , and it was instantly popular , such that several protests were sent to the Era office when she missed an issue . Because of the story 's popularity , the publisher John P. Jewett contacted Stowe about turning the serial into a book . While Stowe questioned if anyone would read Uncle Tom 's Cabin in book form , she eventually consented to the request .
  Fact 1.0: Uncle Tom's Cabin first appeared as a 40-week serial in The National Era.
  Fact 1.1: The National Era was an abolitionist periodical.
  Fact 1.2: The serial started with the June 5, 1851 issue.
  Fact 1.3: Uncle Tom's Cabin was originally intended as a shorter narrative that would run for only a few weeks.
  Fact 1.4: Harriet Beecher Stowe expanded the story significantly.
  Fact 1.5: The expanded story was instantly popular.
  Fact 1.6: Several protests were sent to the National Era office when Stowe missed an issue.
  Fact 1.7: The publisher John P. Jewett contacted Stowe about turning the serial into a book because of the story's popularity.
  Fact 1.8: Stowe questioned whether anyone would read Uncle Tom's Cabin in book form.
  Fact 1.9: Stowe eventually consented to the request to publish the story as a book.
Sentence 2: Uncle Tom 's Cabin Uncle Tom 's Cabin , Boston edition Author Harriet Beecher Stowe Original title Uncle Tom 's Cabin ; or , Life Among the Lowly Illustrator Hammatt Billings ( 1st edition ) Country United States Language English Genre Novel Published Serialized in The National Era for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company . Followed by A Key to Uncle Tom 's Cabin ( 1853 )
  Fact 2.0: The infobox author of Uncle Tom's Cabin is Harriet Beecher Stowe.
  Fact 2.1: The original title of Uncle Tom's Cabin is Uncle Tom's Cabin; or, Life Among the Lowly.
  Fact 2.2: The illustrator of the 1st edition of Uncle Tom's Cabin is Hammatt Billings.
  Fact 2.3: Uncle Tom's Cabin is from the United States.
  Fact 2.4: Uncle Tom's Cabin is written in English.
  Fact 2.5: Uncle Tom's Cabin is a novel.
  Fact 2.6: Uncle Tom's Cabin was serialized in The National Era for ten months, beginning with the June 5, 1851 issue.
  Fact 2.7: Uncle Tom's Cabin was published as a book in two volumes on March 20, 1852, by John P. Jewett and Company.
  Fact 2.8: Uncle Tom's Cabin is followed by A Key to Uncle Tom's Cabin (1853).
  Fact 2.9: The infobox includes an image of the Boston edition of Uncle Tom's Cabin.

Retrieved items:
<item 1>
Uncle Tom's Cabin
See also Twelve Years a Slave ( 1853 ) , bestselling narrative of free negro Solomon Northup published soon after Uncle Tom 's Cabin ( 1852 ) , which documents
facts supporting Stowe 's fictional narrative in detail , as the area where Northup was enslaved was close to the fictional setting of the plantation where much
of Stowe 's narrative takes place . History of slavery in the United States Origins of the American Civil War Ramona , an 1884 novel that attempted to do for
Native Americans in California what Uncle Tom 's Cabin had done for African Americans Riley - Bolten House , North Bethesda , Montgomery County , Maryland ,
plantation house of Isaac Riley listed on the National Register of Historic Places Timeline of the American Civil Rights Movement Collections Major collections
of Uncle Tom 's Cabin books , ephemera , and artifacts reside at the Albert and Shirley Small Special Collections Library at the University of Virginia and the
Harry Ransom Center at the University of Texas at Austin . Notes Jump up ^ Beecher Stowe , Harriet ( 1852 ) . Uncle Tom 's Cabin ; or , Life Among the Lowly .
I. Boston : John P. Jewitt .
</item 1>

<item 2>
Uncle Tom's Cabin
Convinced the book would be popular , Jewett made the unusual decision ( for the time ) to have six full - page illustrations by Hammatt Billings engraved for
the first printing . Published in book form on March 20 , 1852 , the novel sold 3,000 copies on that day alone , and soon sold out its complete print run . A
number of other editions were soon printed ( including a deluxe edition in 1853 , featuring 117 illustrations by Billings ) . In the first year of publication ,
300,000 copies of Uncle Tom 's Cabin were sold . At that point , however , `` demand came to an unexpected halt ... No more copies were produced for many years
, and if , as is claimed , Abraham Lincoln greeted Stowe in 1862 as ' the little woman who wrote the book that made this great war , ' the work had effectively
been out of print for many years . '' Jewett went out of business , and it was not until Ticknor and Fields put the work back in print in November 1862 that
demand began again to increase .
</item 2>

<item 3>
Uncle Tom's Cabin
Historians are undecided if Lincoln actually said this line , and in a letter that Stowe wrote to her husband a few hours after meeting with Lincoln no mention
of this comment was made . Since then , many writers have credited this novel with focusing Northern anger at the injustices of slavery and the Fugitive Slave
Law and helping to fuel the abolitionist movement . Union general and politician James Baird Weaver said that the book convinced him to become active in the
abolitionist movement . Uncle Tom 's Cabin also created great interest in the United Kingdom . The first London edition appeared in May 1852 and sold 200,000
copies . Some of this interest was because of British antipathy to America . As one prominent writer explained , `` The evil passions which Uncle Tom gratified
in England were not hatred or vengeance ( of slavery ) , but national jealousy and national vanity . We have long been smarting under the conceit of America --
we are tired of hearing her boast that she is the freest and the most enlightened country that the world has ever seen .
</item 3>

<item 4>
Uncle Tom's Cabin
Followed by A Key to Uncle Tom 's Cabin ( 1853 ) Events leading to the American Civil War Slavery Northwest Ordinance Kentucky and Virginia Resolutions Battle
of Negro Fort Missouri Compromise Tariff of 1828 Nat Turner 's slave rebellion Nullification Crisis The Amistad Prigg v. Pennsylvania Texas annexation Mexican
-- American War Wilmot Proviso Manifest destiny Underground Railroad Nashville Convention Compromise of 1850 Fugitive Slave Act of 1850 Uncle Tom 's Cabin
Kansas -- Nebraska Act Ostend Manifesto Bleeding Kansas Caning of Charles Sumner Dred Scott v. Sandford The Impending Crisis of the South Brown 's raid on
Harpers Ferry 1860 presidential election Crittenden Compromise Secession of Southern States Star of the West Corwin Amendment Battle of Fort Sumter Uncle Tom 's
Cabin ; or , Life Among the Lowly , is an anti-slavery novel by American author Harriet Beecher Stowe . Published in 1852 , the novel `` helped lay the
groundwork for the Civil War '' , according to Will Kaufman .
</item 4>

<item 5>
Uncle Tom's Cabin
Parfait , Claire . The Publishing History of Uncle 's Tom 's Cabin , 1852 -- 2002 , Aldershot : Ashgate , 2007 . Reynolds , David S. Mightier Than the Sword :
Uncle Tom 's Cabin and the Battle for America , Norton , 2011 . 351 pp . Rosenthal , Debra J. Routledge Literary Sourcebook on Harriet Beecher Stowe 's Uncle
Tom 's Cabin , Routledge , 2003 . Sundquist , Eric J. , ed . New Essays on Uncle Tom 's Cabin , Cambridge University Press , 1986 . Tompkins , Jane . In
Sensational Designs : The Cultural Work of American Fiction , 1790 -- 1860 . New York : Oxford University Press , 1985 . Weinstein , Cindy . The Cambridge
Companion to Harriet Beecher Stowe , Cambridge University Press , 2004 . Williams , Linda . Playing the Race Card : Melodramas of Black and White from Uncle Tom
to O.J. Simpson , Princeton University Press , 2001 .
</item 5>

<item 6>
Uncle Tom's Cabin
The quote is apocryphal ; it did not appear in print until 1896 , and it has been argued that `` The long - term durability of Lincoln 's greeting as an
anecdote in literary studies and Stowe scholarship can perhaps be explained in part by the desire among many contemporary intellectuals ... to affirm the role
of literature as an agent of social change . '' The book and the plays it inspired helped popularize a number of stereotypes about black people . These include
the affectionate , dark - skinned `` mammy '' ; the `` pickaninny '' stereotype of black children ; and the `` Uncle Tom '' , or dutiful , long - suffering
servant faithful to his white master or mistress . In recent years , the negative associations with Uncle Tom 's Cabin have , to an extent , overshadowed the
historical impact of the book as a `` vital antislavery tool . '' Contents ( hide ) 1 Sources 2 Publication 3 Plot 3.1 Eliza escapes with her son , Tom sold ``
down the river '' 3.2 Eliza 's family hunted , Tom 's life with St.
</item 6>

<item 7>
Uncle Tom's Cabin
Stowe , a Connecticut - born teacher at the Hartford Female Seminary and an active abolitionist , featured the character of Uncle Tom , a long - suffering black
slave around whom the stories of other characters revolve . The sentimental novel depicts the reality of slavery while also asserting that Christian love can
overcome something as destructive as enslavement of fellow human beings . Uncle Tom 's Cabin was the best - selling novel of the 19th century and the second
best - selling book of that century , following the Bible . It is credited with helping fuel the abolitionist cause in the 1850s . In the first year after it
was published , 300,000 copies of the book were sold in the United States ; one million copies in Great Britain . In 1855 , three years after it was published ,
it was called `` the most popular novel of our day . '' The impact attributed to the book is great , reinforced by a story that when Abraham Lincoln met Stowe
at the start of the Civil War , Lincoln declared , `` So this is the little lady who started this great war . ''
</item 7>

<item 8>
Uncle Tom's Cabin
Stowe mentioned a number of the inspirations and sources for her novel in A Key to Uncle Tom 's Cabin ( 1853 ) . This non-fiction book was intended to verify
Stowe 's claims about slavery . However , later research indicated that Stowe did not read many of the book 's cited works until after she had published her
novel . Publication The National Era , June 5 , 1851 Uncle Tom 's Cabin first appeared as a 40 - week serial in The National Era , an abolitionist periodical ,
starting with the June 5 , 1851 , issue . It was originally intended as a shorter narrative that would run for only a few weeks . Stowe expanded the story
significantly , however , and it was instantly popular , such that several protests were sent to the Era office when she missed an issue . Because of the story
's popularity , the publisher John P. Jewett contacted Stowe about turning the serial into a book . While Stowe questioned if anyone would read Uncle Tom 's
Cabin in book form , she eventually consented to the request .
</item 8>

<item 9>
Uncle Tom's Cabin
the Planter 's Home Ellen ; or , The Fanatic 's Daughter The Ebony Idol Frank Freeman 's Barber Shop The North and the South ; or , Slavery and Its Contrasts
Mr. Frank , the Underground Mail - Agent The Cabin and Parlor ; or , Slaves and Masters The Black Gauntlet White Acre vs. Black Acre Antifanaticism : A Tale of
the South The Lofty and the Lowly , or Good in All and None All Good Related Josiah Henson 1849 autobiography Uncle Tom 's Cabin Historic Site The Birth of a
Nation Dimples Tit for Tat Uncle Tom syndrome Underground Railroad The National Era Onkel Toms Hütte ( Berlin U-Bahn ) Harriet Beecher Stowe Works `` Let Every
Man Mind His Own Business '' ( 1839 ) Uncle Tom 's Cabin ( 1852 ) A Key to Uncle Tom 's Cabin ( 1853 ) Dred ,
</item 9>

<item 10>
Uncle Tom's Cabin
4 ( January 1960 ) , pp. 421 -- 433 . Jump up ^ The Classic Text : Harriett Beecher Stowe . University of Wisconsin - Milwaukee Library . Special collection
page on traditions and interpretations of Uncle Tom 's Cabin . Retrieved May 15 , 2007 . Archived May 16 , 2008 , at the Wayback Machine . ^ Jump up to : Uncle
Tom 's Cabin , introduction by Amanda Claybaugh , Barnes and Noble Classics , New York , 2003 , p. xvii . Jump up ^ A.M. Arnett , `` Review of James Baird
Weaver by Fred Emory Haynes '' , Political Science Quarterly , Vol. 35 , No. 1 ( March 1920 ) , pp. 154 -- 157 ; and profile of James Baird Weaver Archived
January 2 , 2007 , at the Wayback Machine. , accessed February 17 , 2007 . Jump up ^ Nassau Senior , quoted in Ephraim Douglass Adams , Great Britain and the
American Civil War ( 1958 ) , p. 33 .
</item 10>

<item 11>
Uncle Tom's Cabin
Later , it was translated into almost every major language , including Chinese ( with translator Lin Shu creating the first Chinese translation of an American
novel in 1901 ) and Amharic ( with the 1930 translation created in support of Ethiopian efforts to end the suffering of blacks in that nation ) . The book was
so widely read that Sigmund Freud reported a number of patients with sado - masochistic tendencies who he believed had been influenced by reading about the
whipping of slaves in Uncle Tom 's Cabin . A short article which was published in the oficial newspaper of the Salvadoran government in July 22 , 1853 praised
Harriet Beecher Stowe and her book 's success . Literary significance and criticism As the first widely read political novel in the United States , Uncle Tom 's
Cabin greatly influenced development of not only American literature but also protest literature in general . Later books which owe a large debt to Uncle Tom 's
Cabin include The Jungle by Upton Sinclair and Silent Spring by Rachel Carson . Eliza crosses the Ohio on the cover of Pictures and Stories from Uncle Tom 's
Cabin , Boston : John P. Jewett & Co. , 1853 .
</item 11>

<item 12>
Uncle Tom's Cabin
The book was translated into all major languages , and in the United States it became the second best - selling book after the Bible . A number of the early
editions carried an introduction by Rev James Sherman , a Congregational minister in London noted for his abolitionist views . Uncle Tom 's Cabin sold equally
well in Britain , with the first London edition appearing in May 1852 and selling 200,000 copies . In a few years over 1.5 million copies of the book were in
circulation in Britain , although most of these were infringing copies ( a similar situation occurred in the United States ) . Plot Eliza escapes with her son ,
Tom sold `` down the River '' Full - page illustration by Hammatt Billings for Uncle Tom 's Cabin depicts Eliza telling Uncle Tom that he has been sold and she
is running away to save her child ( first edition : Boston : John P. Jewett and Company , 1852 ) . The book opens with a Kentucky farmer named Arthur Shelby
facing the loss of his farm because of debts .
</item 12>

<item 13>
Uncle Tom's Cabin
Eva 's father Augustine St. Clare buys Tom from the slave trader and takes him with the family to their home in New Orleans . Tom and Eva begin to relate to one
another because of the deep Christian faith they both share . Eliza 's family hunted , Tom 's Life with St. Clare Illustration of Tom and Eva by Hammatt
Billings for the 1853 deluxe edition of Uncle Tom 's Cabin . During Eliza 's escape , she meets up with her husband George Harris , who had run away previously
. They decide to attempt to reach Canada . However , they are tracked by a slave hunter named Tom Loker . Eventually Loker and his men trap Eliza and her family
, causing George to shoot him in the side . Worried that Loker may die , Eliza convinces George to bring the slave hunter to a nearby Quaker settlement for
medical treatment . Back in New Orleans , St. Clare debates slavery with his Northern cousin Ophelia who , while opposing slavery , is prejudiced against black
people . St. Clare , however , believes he is not biased , even though he is a slave owner .
</item 13>

<item 14>
Uncle Tom's Cabin
or , A Leap for Freedom ( 1858 ) The Octoroon ( 1859 ) Related African - American literature Caribbean literature Films featuring slavery Songs of the
Underground Railroad Book of Negroes ( 1783 ) Cotton Plantation Record and Account Book ( 1847 ) Slave Songs of the United States ( 1867 ) Amazing Grace : An
Anthology of Poems about Slavery ( 2002 ) The Hemingses of Monticello ( 2008 ) Documentaries Unchained Memories ( 2003 ) Frederick Douglass and the White Negro
( 2008 ) VIAF : 184680467 LCCN : n96072966 GND : 4305373 - 7 SUDOC : 028195744 BNF : cb120080111 ( data ) Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Uncle_Tom%27s_Cabin&oldid=837606604 '' Categories : 1852 American novels Uncle Tom 's Cabin Cultural history of the
American Civil War Novels by Harriet Beecher Stowe Novels about American slavery Novels first published in serial form Sentimental novels Southern United States
in fiction Works originally published
</item 14>

<item 15>
Uncle Tom's Cabin
Uncle Tom 's Cabin : or Life among the lowly ; frontispiece by John Gilbert ; ornamental title - page by Phiz ; and 130 engravings on wood by Matthew Urlwin
Sears , 1853 ( a searchable facsimile at the University of Georgia Libraries ; DjVu & layered PDF format ) Pictures and stories from Uncle Tom 's Cabin ; `` The
purpose of the editor of this little work , has been to adapt it for the juvenile family circle . The verses have accordingly been written by the authoress for
the capacity of the youngest readers ... '' 1853 ( a searchable facsimile at the University of Georgia Libraries ; DjVu & layered PDF format ) Uncle Tom 's
Cabin at Project Gutenberg Uncle Tom 's Cabin , available at Internet Archive . Scanned , illustrated original editions .
</item 15>

<item 16>
Uncle Tom's Cabin
Reactions to the novel Uncle Tom 's Cabin has exerted an influence equaled by few other novels in history . Upon publication , Uncle Tom 's Cabin ignited a
firestorm of protest from defenders of slavery ( who created a number of books in response to the novel ) while the book elicited praise from abolitionists . As
a best - seller , the novel heavily influenced later protest literature .
</item 16>

<item 17>
Uncle Tom's Cabin
Scanned , illustrated original editions . Uncle Tom 's Cabin Historic Site Free audiobook of Uncle Tom 's Cabin at Librivox More on the lack of international
copyright Uncle Tom 's Cabin for Children From the Collections at the Library of Congress ( hide ) Harriet Beecher Stowe 's Uncle Tom 's Cabin Characters Uncle
Tom Film adaptations Uncle Tom 's Cabin ( 1910 ) Uncle Tom 's Cabin ( 1918 ) Uncle Tom 's Cabin ( 1927 ) Uncle Tom 's Cabin ( 1965 ) Related works A Key to
Uncle Tom 's Cabin Tom show Animation Hittin ' the Trail for Hallelujah Land ( 1931 ) Mickey 's Mellerdrammer ( 1933 ) Uncle Tom 's Bungalow ( 1937 ) Uncle Tom
's Cabaña ( 1947 ) Southern Fried Rabbit ( 1953 ) Anti-Tom literature Aunt Phillis 's Cabin The Planter 's Northern Bride Little Eva : The Flower of the South
Uncle Tom 's Cabin As It Is Uncle Robin 's Cabin `` Uncle Tom 's Cabin '' Contrasted with Buckingham Hall , the Planter 's Home Ellen ; or ,
</item 17>

<item 18>
Uncle Tom's Cabin
Uncle Tom 's Cabin - wikipedia Uncle Tom 's Cabin Jump to : navigation , search This article is about the mid-19th century novel . For other uses , see Uncle
Tom 's Cabin ( disambiguation ) . Uncle Tom 's Cabin Uncle Tom 's Cabin , Boston edition Author Harriet Beecher Stowe Original title Uncle Tom 's Cabin ; or ,
Life Among the Lowly Illustrator Hammatt Billings ( 1st edition ) Country United States Language English Genre Novel Published Serialized in The National Era
for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company .
</item 18>

<item 19>
Uncle Tom's Cabin
In the decade between the publication of Uncle Tom 's Cabin and the start of the American Civil War , between twenty and thirty anti-Tom books were published .
Among these novels are two books titled Uncle Tom 's Cabin As It Is ( one by W.L. Smith and the other by C.H. Wiley ) and a book by John Pendleton Kennedy .
More than half of these anti-Tom books were written by white women , with Simms commenting at one point about the `` Seemingly poetic justice of having the
Northern woman ( Stowe ) answered by a Southern woman . '' Dramatic adaptations George Aiken 's original manuscript for his stage adaptation of Uncle Tom 's
Cabin , 1852 . From the George C. Howard and Family Collection at the Harry Ransom Center . Tom shows Main article : Tom show Even though Uncle Tom 's Cabin was
the best - selling novel of the 19th century , far more Americans of that time saw the story as a stage play or musical than read the book .
</item 19>

<item 20>
Uncle Tom's Cabin
Our clergy hate her voluntary system -- our Tories hate her democrats -- our Whigs hate her parvenus -- our Radicals hate her litigiousness , her insolence ,
and her ambition . All parties hailed Mrs. Stowe as a revolter from the enemy . '' Charles Francis Adams , the American minister to Britain during the war ,
argued later that `` Uncle Tom 's Cabin ; or Life among the Lowly , published in 1852 , exercised , largely from fortuitous circumstances , a more immediate ,
considerable and dramatic world - influence than any other book ever printed . '' A French edition , translated by M.L. Carion ( or by ( Anne - ) Louise Swanton
- Belloc ? ( 1796 -- 1881 ) ) , appeared by 1853 published in Cambrai and in Paris . By 1857 , the novel had been translated into 20 languages , including two
independent translations into Slovene just one year after its original publication , which started the since - then uninterrupted dialogue between American
authors and Slovene translators and readers .
</item 20>
=== END ITEM id=a129e8c7d95231f6 ===

=== ITEM id=2ca95a17ab76be44 ===
Gold sentences and facts:
Sentence 0:  The documentary explores the history of the mile and a half long stretch of road through West Hollywood known as Sunset Strip.
  Fact 0.0: The documentary explores the history of Sunset Strip.
  Fact 0.1: Sunset Strip is a mile and a half long stretch of road.
  Fact 0.2: Sunset Strip runs through West Hollywood.
Sentence 1:  The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.
  Fact 1.0: The film features some early pioneers of the hardcore punk music scene.
  Fact 1.1: Bad Brains is an early hardcore punk pioneer featured in the film.
  Fact 1.2: Black Flag is an early hardcore punk pioneer featured in the film.
  Fact 1.3: D.O.A. is an early hardcore punk pioneer featured in the film.
  Fact 1.4: Minor Threat is an early hardcore punk pioneer featured in the film.
  Fact 1.5: Minutemen is an early hardcore punk pioneer featured in the film.
  Fact 1.6: SSD is an early hardcore punk pioneer featured in the film.
  Fact 1.7: The film features other early hardcore punk pioneers besides those named.

Retrieved items:
<item 1>
Hellfest (American music festival)
Hellfest was an American hardcore punk festival.

 Named for the intense summer heat at the show, the festival originally began featuring hardcore bands before crossing into several genres later on.

 Hellfest was known for its fan-friendly atmosphere, (including a lack of barriers, providing easy access to the stage for stage diving) and for its high
social-awareness, focusing on such causes as animal rights, with many attendees following the straight edge and/or vegan lifestyle.

 It continued as an annual event until it was cancelled in 2005.

 After its cancellation less than thirty-six hours before doors were scheduled to open on the festival's ninth year, some fans, unhappy with the inadequate
processing of refunds, filed small claims court lawsuits against promoter Keith Allen.
</item 1>

<item 2>
Dana Brown
Dana Brown (born December 11, 1959 in Dana Point, California) is an American surfer and filmmaker, and is the oldest son of filmmaker Bruce Brown.

 His films include "The Endless Summer Revisited" (2000) which is made up of unused footage from "The Endless Summer" (1964) and "The Endless Summer II" (1994),
as well as some original interviews with the stars of those films.

 His first all-original film was "Step Into Liquid" (2003) followed by a documentary on the Baja 1000 titled "Dust to Glory" (2005).

 In 2009, he debuted a new film called "Highwater" during the 100th anniversary of the Santa Monica Pier; the film follows life on the North Shore and the
surfers who compete in the Vans Triple Crown of Surfing.

 In 2014, the movie "On Any Sunday, The Next Chapter" continues the saga of motocross documentaries which began with the 1972 Academy Award for Documentary
Feature nominated film "On Any Sunday" (1971).
</item 2>

<item 3>
Sunset Strip curfew riots
The Sunset Strip curfew riots, also known as the "hippie riots", were a series of early counterculture-era clashes that took place between police and young
people on the Sunset Strip in Hollywood, California, beginning in the mid-1966 and continuing on and off through the early 1970s.
</item 3>

<item 4>
The entries cover documentaries on Boston hardcore (All Ages, 2012), punk (Punk’s Not Dead, 2007; American Hardcore, 2006), bipolar disorder, artistic aging,
slavery, archaeology, bookstores, and Charles Bukowski; plus Barbara Hammer’s autobiographical Tender Fictions. Fiction films include Bakshi’s acclaimed X-rated
Heavy Traffic, Heavyweights, several American Pie and Bring It On sequels, Schrader’s Hardcore, Blue Collar, and The
</item 4>

<item 5>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 5>

<item 6>
All Ages: The Boston Hardcore Film
All Ages: The Boston Hardcore Film, a Gallery East Production in association with Stone Films/NYC, is a documentary directed by Drew Stone, which had its world
premier at the Independent Film Festival of Boston on April 27, 2012.

 The film features interviews, archival footage and the music of Boston’s early hardcore bands including Deep Wound, DYS, Gang Green, Impact Unit, Jerry's Kids,
Negative FX, SS Decontrol, The Freeze and The F.U.'s.

 Also featured in the film are interviews with renowned author Michael Patrick MacDonald ("Easter Rising", "All Souls"), Actress Christine Elise McCarthy,
Advertising Executive Jonathan Anastas, Thrasher Magazine Editor Jake Phelps, "American Hardcore" Director Paul Rachman, and Newbury Comics owner Michael
Dreese.

 "All Ages" has been released on DVD with numerous extras and director's commentary.
</item 6>

<item 7>
From the Screen to Your Stereo
From the Screen to Your Stereo is an EP by A New Found Glory (now New Found Glory) released on 28 March 2000 by Drive-Thru Records.

 All the tracks are covers of songs from motion picture soundtracks.

 The album was pressed on 10" vinyl and released in three different colors: light marble blue, marble red, and white.

 The vinyl pressing featured a bonus track.

 In 2002, the album was released on a non-US split with the Japanese band Nicotine entitled Movie Addiction, where on this split, Nicotine also covered songs
from movies.

 In 2007 the band released a follow up, this time a full-length album titled "From the Screen to Your Stereo Part II".
</item 7>

<item 8>
Punk's Not Dead (2007 film)
Punk's Not Dead is a 2007 documentary film directed by Susan Dynner, an American hardcore punk fan.

 The film claims to infiltrate American clubs, malls, recording studios, etc. where it sets out to claim hardcore punk and pop punk music is "thriving" from an
American perspective.

 Its content features performances largely from 1980s hardcore bands and MTV skate punk and pop punk/rock acts.

 It also includes various interviews and behind-the-scenes footage with the bands, labels and fans.
</item 8>

<item 9>
The entries span film, television, documentaries, and film distribution: Philippine series Sine Novela adapts Viva classics; The Doom Generation (1995) is Gregg
Araki’s violent “Teenage Apocalypse” film; Naked Gun 33⅓ concludes its comedy trilogy, while Naked City (1958–63) is a semi-documentary police drama. Night Life
is a zombie comedy; The Runaways portrays the band’s formation and Currie-Jett relationship. Consolidated Film Industries was
</item 9>

<item 10>
Mayor of the Sunset Strip
Mayor of the Sunset Strip is a 2003 documentary film on the life of Rodney Bingenheimer directed by George Hickenlooper, and produced by Chris Carter.

 In 2011, Craig Hlavaty of the "Houston Press" named "Mayor of the Sunset Strip" at number eight on the paper's list of "The 31 Best Music Documentaries of All
Time".

 The film won the Best Documentary Feature at the 2004 Santa Barbara International Film Festival.
</item 10>

<item 11>
American Tragedy (album)
American Tragedy is the second studio album by American rap rock band Hollywood Undead.

 Production for the album began following the induction of Daniel Murillo into the band in early 2010 and lasted until December.

 Don Gilmore and Ben Grosse, who helped produce the band's debut album, "Swan Songs" (2008), also returned to produce the album along with several other
producers including Kevin Rudolf, Sam Hollander, Dave Katz, Griffin Boice, Jeff Halavacs, and Jacob Kasher.

 The album is musically heavier and features darker lyrical content than the band's previous effort.

 Originally set to release in March, "American Tragedy" was released on April 5, 2011 in the United States and was released on various other dates that month in
other countries.

 A remix of the album, "American Tragedy Redux", was released on November 21, 2011.
</item 11>

<item 12>
A broad film, television, documentary, and industry collection spans silent-era cinema through 2010, covering action, comedy, drama, horror, musicals, noir, and
more. Highlights include *The Razor’s Edge*, *The Little Foxes*, *Die Hard*, *Unbreakable*, *Signs*, *The Straight Story*, *West Side Story*, and *Rogue One*.
Documentaries address music, war, politics, disability, and culture. Profiles feature Bruce Willis, David
</item 12>

<item 13>
The entries survey documentaries, films, TV, and film-related concepts: Los Angeles hip-hop, Aboriginal country music, Latin American politics, oceans, nerd
culture, Iraqi life and war, Bougainville, education, disability, poetry, surfing, and family relationships. Featured works include *Gasland*, *Baghdad ER*,
*War/Dance*, *First Life*, and *The Coconut Revolution*. Several received major awards or nominations. The material also profiles filmmaker Wayne Coles-Janess
and defines
</item 13>

<item 14>
Sunset Strip (2012 film)
Sunset Strip is a 2012 documentary directed by Hans Fjellestad, and produced by Tommy Alastra.

 The documentary explores the history of the mile and a half long stretch of road through West Hollywood known as Sunset Strip.
</item 14>

<item 15>
The Celluloid Closet
The Celluloid Closet is a 1995 American documentary film directed and written by Rob Epstein and Jeffrey Friedman.

 The film is based on Vito Russo's book of the same name first published in 1981 and on lecture and film clip presentations he gave in 1972–1982.

 Russo had researched the history of how motion pictures, especially Hollywood films, had portrayed gay, lesbian, bisexual and transgender characters.
</item 15>

<item 16>
Riot on Sunset Strip
Riot on Sunset Strip is a 1967 counterculture-era exploitation movie, released by American International Pictures.

 It was filmed and released within four months of the late-1966 Sunset Strip curfew riots.
</item 16>

<item 17>
Hardcore (1979 film)
Hardcore is a 1979 American crime drama film written and directed by Paul Schrader and starring George C. Scott, Peter Boyle and Season Hubley.

 The story concerns a father searching for his daughter, who has vanished only to appear in a pornographic film.

 Writer-director Schrader had previously written the screenplay for Martin Scorsese's "Taxi Driver", and both films share a theme of exploring an unseen
subculture.
</item 17>

<item 18>
American Hardcore (film)
American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.

 It is based on the book "" also written by Blush.

 It was released on September 22, 2006 on a limited basis.

 The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.

 It was released on DVD by Sony Pictures Home Entertainment on February 20, 2007.
</item 18>

<item 19>
I Against I
I Against I is the third studio album by the American hardcore punk band Bad Brains.

 It was released in November 1986 through SST Records with the catalog number SST 065.

 The best-selling album in the band's catalog, "I Against I" is a critically acclaimed album that mixes American hardcore punk with funk, soul, reggae and heavy
metal.

 It is also included in the book "1001 Albums You Must Hear Before You Die".

 The album featured an MTV video for the title track directed by Paul Rachman who later went on to direct the documentary feature film "American Hardcore".
</item 19>

<item 20>
Sunset Strip
Sunset Strip is the mile-and-a-half (2.4 km) stretch of Sunset Boulevard that passes through West Hollywood, California.

 It extends from West Hollywood's eastern border with Hollywood at Crescent Heights Boulevard to its western border with Beverly Hills at Sierra Drive.

 Sunset Strip is probably the best-known portion of Sunset Boulevard, with boutiques, restaurants, rock clubs, and nightclubs.

 It is also known for its array of huge, colorful billboards.
</item 20>
=== END ITEM id=2ca95a17ab76be44 ===

=== ITEM id=6cd471caea2cc89a ===
Gold sentences and facts:
Sentence 0: The following season , a cancerous desmoid tumor was found in Dravecky 's pitching arm . On October 7 , 1988 , he underwent surgery , which removed half of the deltoid muscle in his pitching arm and froze the humerus bone in an effort to eliminate all of the cancerous cells . Doctors advised Dravecky to wait until 1990 to pitch again , but Dravecky was determined to pitch in 1989 . By July 1989 , he was pitching in the minors , and on August 10 , he made a highly publicized return to the major leagues , pitching eight innings and defeating Cincinnati 4 -- 3 . In his following start , five days later in Montreal , Dravecky pitched three no - hit innings , but in the fifth inning , he felt a tingling sensation in his arm . In the sixth inning , he started off shaky , allowing a home run to the leadoff batter and then hitting the second batter , Andrés Galarraga . Then , on his first pitch to Tim Raines , his humerus bone snapped ; the sound of it breaking could be heard throughout the stadium . Dravecky collapsed on the mound . He 'd suffered a clean break midway between his shoulder and elbow , ending his season .
  Fact 0.0: The following season, a cancerous desmoid tumor was found in Dravecky's pitching arm.
  Fact 0.1: On October 7, 1988, Dravecky underwent surgery.
  Fact 0.2: The surgery removed half of the deltoid muscle in Dravecky's pitching arm.
  Fact 0.3: The surgery froze the humerus bone in Dravecky's pitching arm in an effort to eliminate all of the cancerous cells.
  Fact 0.4: Doctors advised Dravecky to wait until 1990 to pitch again.
  Fact 0.5: Dravecky was determined to pitch in 1989.
  Fact 0.6: By July 1989, Dravecky was pitching in the minors.
  Fact 0.7: On August 10, Dravecky made a highly publicized return to the major leagues.
  Fact 0.8: In that return, Dravecky pitched eight innings and defeated Cincinnati 4-3.
  Fact 0.9: In his following start, five days later in Montreal, Dravecky pitched three no-hit innings.
  Fact 0.10: In the fifth inning of that start, Dravecky felt a tingling sensation in his arm.
  Fact 0.11: In the sixth inning, Dravecky started off shaky.
  Fact 0.12: In the sixth inning, Dravecky allowed a home run to the leadoff batter.
  Fact 0.13: In the sixth inning, Dravecky hit the second batter, Andrés Galarraga.
  Fact 0.14: On his first pitch to Tim Raines, Dravecky's humerus bone snapped.
  Fact 0.15: The sound of the bone breaking could be heard throughout the stadium.
  Fact 0.16: Dravecky collapsed on the mound.
  Fact 0.17: Dravecky suffered a clean break midway between his shoulder and elbow.
  Fact 0.18: The broken bone ended Dravecky's season.

Retrieved items:
<item 1>
Houston Astros
Surgery was done to save his life , but the Astros had lost their ace pitcher after a 10 -- 4 start with a stingy 1.89 ERA . Richard attempted a comeback , but
would never again pitch a big league game . After the loss of Richard and some offensive struggles , the Astros slipped to third place in the division behind
the Dodgers and the Reds . They bounced back to first with a ten - game winning streak , but the Dodgers had regained a two - game lead when they arrived in
Houston on September 9 . The Astros won the first two games of that series and the two teams were tied for the division lead . The Astros held a three - game
lead over the Dodgers with three games left in the season against the Dodgers . The Dodgers swept the series games , forcing a one - game playoff the next day .
The Astros would however win the one - game playoff 7 - 1 , and advance to their first post-season . The team would face the Philadelphia Phillies in the 1980
National League Championship Series . The Phillies sent out Steve Carlton in game one of the NLCS after a six - hour flight the night before .
</item 1>

<item 2>
2005 World Series
In the White Sox half of the fourth , Joe Crede hit what turned out to be the game - winning home run . In the bottom of the eighth , Scott Podsednik hit a
triple with Pierzynski on second off of Russ Springer for an insurance run . Roger Clemens recorded his shortest World Series start , leaving after the second
inning with 53 pitches , including 35 for strikes , due to a sore hamstring that he had previously injured ( which had caused him to also miss his last regular
season start ) as the loss went to Wandy Rodríguez . José Contreras pitched seven innings , allowing three runs on six hits for the win . Before exiting ,
Contreras allowed a leadoff double by Willie Taveras with no outs . Neal Cotts entered the game in the top of the eighth inning . It marked the first time in
five games that the White Sox had gone to their bullpen . Cotts pitched ​ ⁄ innings before Bobby Jenks was called upon by manager Ozzie Guillén to relieve him .
Guillen signaled for the large pitcher by holding his arms out wide and then up high .
</item 2>

<item 3>
Dave Dravecky
Then , on his first pitch to Tim Raines , his humerus bone snapped ; the sound of it breaking could be heard throughout the stadium . Dravecky collapsed on the
mound . He 'd suffered a clean break midway between his shoulder and elbow , ending his season . The Giants won the National League pennant in 1989 ( defeating
the Chicago Cubs in the NLCS in five games ) , and in the post-game celebration , Dravecky 's arm was broken a second time when he was running out to the mound
to celebrate . A doctor examining Dravecky 's x-rays noticed a mass in his arm , which turned out to be malignant . Dravecky 's cancer had returned , ending his
career . Eighteen days later , Dravecky retired from baseball with a 64 -- 57 record with 558 strikeouts and a 3.13 ERA in 1,062 2⁄3 innings . He won the 1989
Willie Mac Award honoring his spirit and leadership .
</item 3>

<item 4>
Dave Dravecky
Both retrieved from Google News May 23 , 2013 . Jump up ^ Dravecky , Dave ( 2004 ) . Called Up : Stories of Life and Faith from the Great Game of Baseball .
Zondervan . p. 162 . ISBN 031087159X . Jump up ^ Thomas , Robert ( August 9 , 1989 ) . `` Dravecky is Back on Center Stage '' . New York Times . Retrieved June
24 , 2010 . ^ Jump up to : Thomas , Robert ( August 17 , 1989 ) . `` Dravecky Was Told He Risked Fracture '' . New York Times . Retrieved June 24 , 2010 . Jump
up ^ Associated Press ( June 19 , 1991 ) . `` SPORTS PEOPLE : BASEBALL ; Dravecky 's Left Arm Amputated , Giants Say '' . New York Times . Retrieved June 24 ,
2010 . Jump up ^ Associated Press ( October 10 , 1989 ) . `` Dravecky Hurt Again '' .
</item 4>

<item 5>
2017 World Series
J. Pierzynski Harold Reynolds Frank Robinson Ken Singleton John Smoltz Jeff Torborg Tom Verducci Guest commentators Bret Boone David Cone Terry Francona Luis
Gonzalez Ozzie Guillén Al Leiter David Ortiz A.J. Pierzynski Lou Piniella Jimmy Rollins Nick Swisher Field reporters Erin Andrews Curt Menefee Chris Myers Ken
Rosenthal Studio hosts Greg Amsinger Kevin Burkhardt Chip Caray Brian Kenny Keith Olbermann Patrick O'Neal Chris Rose Rob Stone Jeanne Zelasko Studio analysts
Eric Byrnes Keith Hernandez Raúl Ibañez Gabe Kapler Kevin Kennedy Kevin Millar C.J. Nitkowski Dan Plesac Billy Ripken Pete Rose Mark Sweeney Frank Thomas Mitch
Williams Dontrelle Willis Dave Winfield Lore The Flip Play ( 2001 ) Steve Bartman ( 2003 ) Yankees -- Red Sox rivalry The 53 - Minute 7th Inning ( 2015 )
Regular season 1998 Major League Baseball home run record chase Philip Humber 's perfect game ( 2012 ) World Series games The Last Night of the Yankee Dynasty (
2001 ) Game 6 of the 2011 World Series Walk -
</item 5>

<item 6>
2017 World Series
Morrow relieved Darvish and in the process became only the second pitcher to pitch in all seven games of a single World Series , joining Darold Knowles in the
1973 World Series . McCullers lasted only 2 ​ ⁄ innings himself ; he allowed three hits and hit a World Series record four batters . This was the first Game 7
in World Series history where neither starting pitcher got past the third inning . The Dodgers failed to score a run and left eight men on base through five
innings . Ethier , pinch hitting , scored Pederson on a single in the sixth inning for the Dodgers ' only run . They only had one hit in 13 chances with runners
in scoring position in the game . Kershaw pitched four scoreless innings of relief in the game , and in the process , he broke Orel Hershiser 's Dodgers
postseason record with his 33rd strikeout .
</item 6>

<item 7>
Houston Astros
The starting rotation would feature Roy Oswalt and Brandon Backe as numbers one and two . Wandy Rodríguez , Chacón and Chris Sampson rounded out the bottom
three slots in the rotation . Woody Williams had retired after a 0 -- 4 spring training and Jason Jennings was now with Texas . On the other side of the roster
, the Astros would start without Kazuo Matsui , who was on a minor league rehab assignment after a spring training injury . The Astros regressed in 2008 and
2009 , finishing with records of 86 -- 75 and 74 -- 88 , respectively . Manager Cecil Cooper was fired after the 2009 season . 2010 -- 2014 : 100 - loss seasons
, move to the AL West and rebuilding ( edit ) The 2010 season was the first season as Astros manager for Brad Mills , who was previously the bench coach of the
Boston Red Sox . The Astros struggled throughout a season that was marked by trade - deadline deals that sent longtime Astros to other teams . On July 29 , the
Astros ' ace starting pitcher , Roy Oswalt , was dealt to the Philadelphia Phillies for J.A.
</item 7>

<item 8>
Houston Astros
An Astros lead was lost when Bob Boone hit a two - out single in the second , but the Astros tied the game in the sixth with an Alan Ashby single scoring Denny
Walling . Houston took a 5 -- 2 lead in the seventh , however the Phillies came back with five runs in the inning . The Astros came back against Tug McGraw with
four singles and two two - out runs . Now in extra innings , Garry Maddox doubled in Del Unser with one out to give the Phillies an 8 -- 7 lead . The Astros
failed to score in the bottom of the tenth . 1981 -- 1985 ( edit ) Astros starting pitcher Nolan Ryan in 1983 A 1981 player strike ran between June 12 and
August 10 . Ultimately , the strike would help the Astros get into the playoffs . Nolan Ryan and Bob Knepper picked up steam in the second half of the season .
Ryan threw his fifth no - hitter on September 26 and finished the season with a 1.69 ERA . Knepper finished with an ERA of 2.18 .
</item 8>

<item 9>
2005 World Series
Trailing 7 - 5 , Houston tried to rally with the tying runs on first and third and two outs after a Uribe error . Game 2 starter Mark Buehrle earned the save
for winning pitcher Dámaso Marte when Everett popped out , bringing Chicago one game closer to its first championship in 88 years . Buehrle became the first
pitcher to start a game in the Series and save the next one since Bob Turley of the Yankees in the 1958 World Series . Many records were set or tied besides
time and innings : The teams combined to use 17 pitchers ( nine for the White Sox , eight for the Astros ) , throwing a total of 482 pitches , and walking 21
batters ( a dozen by Chicago , nine by Houston ) ; 43 players were used ( the White Sox used 22 and the Astros used 21 ) , and 30 men were left on base ( 15 for
each team ) , all new high - water marks in Fall Classic history . Scott Podsednik set a new all - time record with eight official at - bats in this game .
</item 9>

<item 10>
Houston Astros
Happ and two minor league players . On July 31 , outfielder Lance Berkman was traded to the New York Yankees for minor leaguers Jimmy Paredes and Mark Melancon
. The Astros finished with a record of 76 - 86 . On July 30 , 2011 , the Astros traded OF Hunter Pence , the team 's 2010 leader in home runs , to the
Philadelphia Phillies . On July 31 , they traded OF Michael Bourn to the Atlanta Braves . On September 17 , the Astros clinched their first 100 - loss season in
franchise history , On September 28 , the Astros ended the season with an 8 -- 0 home loss to the St. Louis Cardinals . Cardinals pitcher Chris Carpenter
pitched a complete game , two - hit shutout in the game , enabling the Cardinals to win the National League Wild Card , where they went on to beat the Texas
Rangers in the World Series , with Lance Berkman being a key player in their championship victory . The Astros finished with a record of 56 -- 106 , the worst
single - season record in franchise history ( a record which would be broken the following season ) .
</item 10>

<item 11>
Houston Astros
Name Position Date retired 5 Bagwell , Jeff Jeff Bagwell 1B , Coach August 26 , 2007 7 Biggio , Craig Craig Biggio C , OF , 2B August 17 , 2008 24 Wynn , Jimmy
Jimmy Wynn OF June 25 , 2005 25 Cruz , José José Cruz OF , Coach October 3 , 1992 32 Umbricht , Jim Jim Umbricht April 12 , 1965 33 Scott , Mike Mike Scott
October 3 , 1992 34 Ryan , Nolan Nolan Ryan September 29 , 1996 40 Wilson , Don Don Wilson April 13 , 1975 49 Dierker , Larry Larry Dierker P , Manager May 19 ,
2002 42 Robinson , Jackie Jackie Robinson All MLB April 15 , 1997 The number 42 is retired by Major League Baseball in honor of Jackie Robinson . Source : Out
of circulation , but not retired ( edit ) 57 : Has not been reissued since former Astros pitcher Darryl Kile died as an active player with the St. Louis
Cardinals in 2002 .
</item 11>

<item 12>
2017 World Series
This was the first time since the 2001 World Series and 2002 World Series that back - to - back Fall Classics had a Game 7 . The starting pitchers for this game
were the same as in the third game : McCullers and Darvish . Springer doubled to open the game and scored the first run on an error by Bellinger , which allowed
Bregman to reach second base . Bregman stole third base and scored on an Altuve groundout . McCann scored the next inning on a groundout hit by the pitcher
McCullers . Springer hit a two - run home run , his fifth of the series , tying Reggie Jackson and Chase Utley for most home runs in a single World Series and
setting a new record with 29 total bases in any postseason series . As in Game 3 , Darvish lasted only ​ 1 ⁄ innings ( tying the shortest outing of his career )
and became the third pitcher with two starts of less than two innings in a World Series , and the first since Art Ditmar in the 1960 World Series .
</item 12>

<item 13>
2005 World Series
Guillen signaled for the large pitcher by holding his arms out wide and then up high . In the postgame conference , the Sox manager joked that he wanted to be
clear he was asking for `` The Big Boy . '' Jenks returned in the ninth to earn the save , giving the White Sox a 1 -- 0 lead in the series . Game 2 ( edit )
Sunday , October 23 , 2005 7 : 16 pm ( CDT ) at U.S.
</item 13>

<item 14>
2017 World Series
Game 1 : The ceremonial first pitch was thrown out by members of former Dodger Jackie Robinson 's family , including his widow Rachel . The game marked the 45th
anniversary of Robinson 's death , and the 2017 season was the 70th anniversary of his breaking of the baseball color line . Keith Williams Jr. , a gospel
singer , performed `` The Star - Spangled Banner '' , the national anthem . Game 2 : Fernando Valenzuela threw out the ceremonial first pitch to Steve Yeager ;
both were introduced by retired Dodgers broadcaster Vin Scully . Country music 's Brad Paisley performed the national anthem . Game 3 : Houston Texans defensive
end J.J. Watt , who had raised $37 million for Hurricane Harvey victims , threw out the first pitch . The ball was given to him by Astros ' Hall of Famer Craig
Biggio . The national anthem was performed by Texas Air National Guard Master Sergeant Promise Harris . Game 4 : Hailey Dawson , a seven - year - old girl from
Nevada , threw out the ceremonial first pitch using a 3D printed hand . The national anthem was performed by the Houston Police Department Quartet .
</item 14>

<item 15>
Houston Astros
As the season came to a close , the Astros found themselves again in ninth place and with a winning percentage below . 500 . The team looked good on paper , but
could not make it work on the field . April 15 , 1968 saw a pitching duel for the ages . The Astros ' Don Wilson and the Mets ' Tom Seaver faced each other in a
pitching duel that lasted six hours . Seaver went ten innings , allowing no walks and just two hits . Wilson went nine innings , allowing five hits and three
walks . After the starters exited , eleven relievers ( seven for the Mets and four for the Astros ) tried to end the game . The game finally ended in the 24th
inning when Aspromonte hit a shot toward Mets shortstop Al Weis . Weis had been perfect all night at short , but he was not quick enough to make the play . The
ball zipped into left field , allowing Norm Miller to score . With baseball expansion and trades , the Astros had dramatically changed in 1969 .
</item 15>

<item 16>
Dave Dravecky
Fred Anderson Johnny Antonelli Jesse Barnes Virgil Barnes Jim Barr Larry Benton Vida Blue Tom Bradley Madison Bumgarner John Burkett Matt Cain Mark Davis Phil
Douglas Dave Dravecky Shawn Estes Freddie Fitzsimmons Mark Gardner Rubén Gómez Harry Gumbert Atlee Hammaker Liván Hernández Al Holland Carl Hubbell Larry Jansen
Bob Knepper Mike Krukow Mark Leiter Tim Lincecum Bill Lohrman Sal Maglie Juan Marichal Rube Marquard Christy Mathewson Joe McGinnity Hugh McQuillan Cliff Melton
John Montefusco Terry Mulholland Art Nehf Gaylord Perry Rick Reuschel Kirk Rueter Rosy Ryan Jack Sanford Jason Schmidt Hal Schumacher Bill Swift Dummy Taylor
Jeff Tesreau Bill Voiselle Bill Walker Barry Zito VIAF : 77929919 LCCN : n89666209 Retrieved from `` https://en.wikipedia.org/w/index.
</item 16>

<item 17>
Dave Dravecky
1980 : Brett 1981 : Bench 1982 : Thornton 1983 : Knight 1984 : Robinson 1985 : Reuschel 1986 : Leonard 1987 : Molitor 1988 : Oester 1989 : Dravecky 1990 : Bream
1991 : Wegman 1992 : Lansford 1993 : Olerud 1994 : Dawson 1995 : Abbott 1996 : Vizquel 1997 : Davis 1998 : Cone 1999 : Casey 2000 : Giambi 2001 : Schilling 2002
: Salmon 2003 : Moyer 2004 : Hoffman 2005 : Biggio 2006 : Loretta 2007 : Sweeney 2008 : Lester 2009 : Teahen 2010 : Hudson 2011 : Butler 2012 : Zito 2013 :
Ibañez 2014 : Gordon 2015 : Wainwright 2016 : McGowan New York / San Francisco Giants Opening Day starting pitchers Red Ames Fred Anderson Johnny Antonelli
Jesse Barnes Virgil Barnes Jim Barr Larry Benton Vida Blue Tom Bradley Madison
</item 17>

<item 18>
Houston Astros
McMullen showed the city of Houston that he too wanted a winning team , signing nearby Alvin , Texas native Nolan Ryan to the first million - dollar - a-year
deal . Ryan had four career no - hitters already and had struck out 383 in one season . 1980 : on the brink ( edit ) Joe Morgan returned in 1980 . Now back in
Houston with two MVP awards and two World Series rings , Morgan wanted to help make the Astros a pennant winner . The 1980 pitching staff was one of the best
Houston ever had , with the fastball of Ryan , the knuckleball of Joe Niekro and the terrifying 6 ft 8 in frame of J.R. Richard . Teams felt lucky to face Ken
Forsch , who was a double - digit winner in the previous two seasons . Richard became the first Astros pitcher to start an All - Star game . After a medical
examination three days later , Richard was told to rest his arm and he collapsed during a July 30 workout . He had suffered a stroke after a blood clot in the
arm apparently moved to his neck and cut off blood flow to the brain .
</item 18>

<item 19>
Dave Dravecky
Crisis and comeback ( edit ) The following season , a cancerous desmoid tumor was found in Dravecky 's pitching arm . On October 7 , 1988 , he underwent surgery
, which removed half of the deltoid muscle in his pitching arm and froze the humerus bone in an effort to eliminate all of the cancerous cells . Doctors advised
Dravecky to wait until 1990 to pitch again , but Dravecky was determined to pitch in 1989 . By July 1989 , he was pitching in the minors , and on August 10 , he
made a highly publicized return to the major leagues , pitching eight innings and defeating Cincinnati 4 -- 3 . In his following start , five days later in
Montreal , Dravecky pitched three no - hit innings , but in the fifth inning , he felt a tingling sensation in his arm . In the sixth inning , he started off
shaky , allowing a home run to the leadoff batter and then hitting the second batter , Andrés Galarraga .
</item 19>

<item 20>
Houston Astros
On October 31 , the Astros declined a contract option on Jeff Bagwell for 2007 , ending his 15 - year Astros career and leading to his retirement . Roger
Clemens and Andy Pettitte filed for free agency . On December 12 , the Astros traded Willy Taveras , Taylor Buchholz , and Jason Hirsh to the Colorado Rockies
for Rockies pitchers Jason Jennings and Miguel Asencio . A trade with the White Sox , involving the same three Astros in exchange for Jon Garland , had been
nixed a few days earlier when Buchholz reportedly failed a physical . In the end , Taveras continued to develop and Hirsh had a strong 2007 rookie campaign ,
while Jennings was often injured and generally ineffective . Astros ' outfielder Orlando Palmeiro , 2007 On April 28 , 2007 , the Astros purchased the contract
of top minor league prospect Hunter Pence . He debuted that night , getting a hit and scoring a run . By May 2007 , the Astros had suffered one of their worst
recent losing streaks ( 10 games ) .
</item 20>
=== END ITEM id=6cd471caea2cc89a ===

=== ITEM id=5a36e90babe85ab8 ===
Gold sentences and facts:
Sentence 0: On February 25, 2017 he lost to Jarrett Hurd for the International Boxing Federation light middleweight world title.
  Fact 0.0: On February 25, 2017, this person lost to Jarrett Hurd.
  Fact 0.1: The February 25, 2017 loss was for the International Boxing Federation light middleweight world title.
Sentence 1: Jarrett Hurd (born August 31, 1990) is an American light middleweight boxer from Accokeek, Maryland.
  Fact 1.0: Jarrett Hurd was born on August 31, 1990.
  Fact 1.1: Jarrett Hurd is an American light middleweight boxer.
  Fact 1.2: Jarrett Hurd is from Accokeek, Maryland.

Retrieved items:
<item 1>
Tony Bonello
Tony Bonello is an Australian professional mixed martial artist and grappler who is currently signed to ONE FC.

 A professional competitor since 2000, he has formerly competed for EliteXC, King of the Cage and Pancrase.

 Bonello is the former, King of the Cage Middleweight Superfight Champion, the former King of the Cage Light Heavyweight Champion, and the former King of the
Cage Cruiserweight Champion.

 14 of his 16 career wins have come by way of submission.
</item 1>

<item 2>
Tony Harrison (boxer)
On February 25, 2017 he lost to Jarrett Hurd for the International Boxing Federation light middleweight world title.

 The fight was originally supposed to be a title eliminator for the right to fight Jermall Charlo, but when Charlo vacated the title, the fight was elevated to
be for the vacant title.

 Harrison boxed well for majority of the first half of the fight but began to fade thereafter the finish came in round 9 when Hurd landed a right hand that
floored Harrison,
</item 2>

<item 3>
Jack Marshman
Jack "Hammer" Marshman (born December 19, 1989) is a Welsh mixed martial artist.

 He was the Middleweight Cage Warriors Fighting Championship (CWFC) champion and Lonsdale Middleweight Champion.

 He currently competes in Middleweight division in the Ultimate Fighting Championship(UFC).
</item 3>

<item 4>
Richard Williams (boxer)
Richard "The Secret" Williams ( (1971--) 09 1971 (age (2017)-(1971)-((11)<(05)or(11)==(05)and(30)<(09)) ) is an English professional light middle/middle/super
middleweight boxer of the 1990s, 2000s and 2010s who won the International Boxing Organization (IBO) light middleweight title, and Commonwealth light
middleweight title (twice), and was a challenger for the International Boxing Organization (IBO) light middleweight title against Sergio Gabriel Martinez, and
British Boxing Board of Control (BBBofC) British middleweight title against Howard Eastman, his professional fighting weight varied from 149+3/4 lb , i.e. light
middleweight to 162+1/4 lb , i.e. super middleweight.

 Richard Williams is trained by Brian Lawrence, and managed by Barry Hearn, and John Rooney.
</item 4>

<item 5>
Nedal Hussein
Oriental and Pacific Boxing Federation (OPBF) featherweight title against Hiroyuki Enoki, and Oriental and Pacific Boxing Federation (OPBF) super featherweight
title against Takashi Uchiyama, his professional fighting weight varied from 117+1/4 lb , i.e. bantamweight to 132+3/4 lb , i.e. lightweight.
</item 5>

<item 6>
Scott Dixon (boxer)
featherweight to 167+1/2 lb , i.e. Super middleweight.
</item 6>

<item 7>
Scott Dixon (boxer)
"Super" Scott Dixon ( (1976--) 28 1976 (age (2017)-(1976)-((11)<(09)or(11)==(09)and(30)<(28)) ) ) born in Hamilton is a Scottish professional feather/super
feather/light/light welter/welter/light middle/middle/super middleweight boxer of the 1990s, 2000s and 2010s, who won the British Boxing Board of Control
(BBBofC) Scottish Area welterweight title, World Boxing Board (WBB) welterweight title, World Boxing Union (German Version) super middleweight title, and
Commonwealth welterweight title, and was a challenger for the World Athletic Association (WAA) welterweight title against Michael Carruth, BBBofC British
welterweight title against Derek Roche, World Boxing Federation (WBF) light middleweight title against Steve Roberts, World Boxing Organization (WBO)
Inter-Continental light middleweight title against Anthony Farnell, and World Boxing Union (WBU) light middleweight title against Mehrdad Takalobigashi, his
professional fighting weight varied from 125 lb , i.e.
</item 7>

<item 8>
David Branch (fighter)
David Branch (born September 26, 1981) is an American mixed martial artist currently competing in the Middleweight division of the Ultimate Fighting
Championship.

 A professional competitor since 2007, he has also formerly competed for the World Series of Fighting, Bellator, Shark Fights, and Titan FC.

 Branch was the inaugural World Series of Fighting Light Heavyweight and Middleweight Champion.

 He is currently ranked as the #9 Middleweight in the world according to Sherdog.
</item 8>

<item 9>
On February 25, 2017, Tony Harrison challenged Jarrett Hurd for the vacant IBF light-middleweight title, after the bout was upgraded from an eliminator; Hurd
stopped him with a knockdown in round nine. Hurd is an American boxer from Maryland. The remaining entries profile middleweight MMA fighters Vitor Belfort,
David Branch, Kelvin Gastelum, Rashad Evans, Luke Zachrich, Sam Alvey, Luke Barnatt, Jack Marshman, Paulo
</item 9>

<item 10>
Andre Thysse
Andre Thysse ( (1968--) 07 1968 (age (2017)-(1968)-((11)<(02)or(11)==(02)and(30)<(07)) ) ) born in Germiston, is a South African professional super middle/light
heavyweight boxer of the 1990s and 2000s who won the Gauteng super middleweight Title, South African super middleweight title, and Commonwealth super
middleweight title, and was a challenger for the International Boxing Organization (IBO) super middleweight title against Brian Magee, World Boxing Council
(WBC) super middleweight title against Markus Beyer, World Boxing Council (WBC) International super middleweight title against Mikkel Kessler, WBC International
super middleweight title against Jürgen Brähmer, World Boxing Council (WBC) Continental Americas super middleweight title against Lucian Bute, World Boxing
Council (WBC) International light heavyweight title against Adrian Diaconu, and International Boxing Federation (IBF) Australasian super middleweight title
against Sakio Bika, his professional fighting weight varied from 163+3/4 lb , i.e.
</item 10>

<item 11>
Jarrett Hurd
Jarrett Hurd (born August 31, 1990) is an American light middleweight boxer from Accokeek, Maryland.
</item 11>

<item 12>
Steve Foster (boxer)
Steve "The Viking" Foster ( (1960--) 28 1960 (age 56 ) ) born in Salford is a retired English professional boxer of the 1980s and '90s who won the Commonwealth
light middleweight title and IBF Inter-Continental light middleweight title, and was a challenger for the World Boxing Association (WBA) Inter-Continental light
middleweight title against Shaun Cummins, BBBofC British light middleweight title against Robert McCracken, International Boxing Federation (IBF)
Inter-Continental light middleweight title against Bahre Ahmeti, World Boxing Organization (WBO) light middleweight title against Ronald "Winky" Wright, BBBofC
British middleweight title against Howard Eastman, World Boxing Federation (WBF) middleweight title against Cornelius Carr, and International Boxing
Organization (IBO) middleweight title against Mpush Makambi, his professional fighting weight varied from 146 lb , i.e. welterweight to 167 lb , i.e. super
middleweight.
</item 12>

<item 13>
Nedal Hussein
Nedal "Skinny" Hussein (born 1 December 1977) is an Australian professional bantam/super bantam/feather/super feather/Lightweight boxer of the 1990s and 2000s
who won the Australian super bantamweight title, Australian bantamweight title, International Boxing Federation (IBF) Pan Pacific featherweight title, World
Boxing Federation (WBF) featherweight title, World Boxing Union (WBU) super bantamweight title, World Boxing Organization (WBO) Asia Pacific super featherweight
title, International Boxing Federation (IBF) Pan Pacific super featherweight title, International Boxing Organization (IBO) Inter-Continental super
featherweight title, and Commonwealth super bantamweight title, and was a challenger for the World Boxing Council (WBC) International super bantamweight title
against Manny Pacquiao, World Boxing Council (WBC) super bantamweight title against Óscar Larios, World Boxing Organization (WBO) featherweight title against
Scott Harrison, Oriental and Pacific Boxing Federation (OPBF) featherweight title against Hiroyuki Enoki,
</item 13>

<item 14>
Kevin Kelly (boxer)
Kevin "Bones" Kelly (born August 7, 1969 in La Perouse, New South Wales) is an Australian retired professional welter/light middle/middleweight boxer of the
1990s and 2000s who won the South Australia State welterweight title, New South Wales (Australia) State welterweight title, New South Wales (Australia) State
light middleweight title, Australian light middleweight title, Pan Asian Boxing Association (PABA) light middleweight title, World Boxing Union (WBU)
middleweight title, and Commonwealth light middleweight title (twice), and was a challenger for the World Boxing Association (WBA) World light middleweight
title against David Reid, and World Boxing Organization (WBO) Inter-Continental light middleweight title against Gary Lockett, his professional fighting weight
varied from 142 lb , i.e. welterweight to 158+1/4 lb , i.e. middleweight.
</item 14>

<item 15>
Andre Thysse
super middleweight to 175 lb , i.e. light heavyweight.
</item 15>

<item 16>
Luke Zachrich
Luke Zachrich (born October 1, 1981) is an American mixed martial artist and former professional boxer who formerly competed in the Middleweight division of the
Ultimate Fighting Championship A professional mixed martial arts competitor since 2006, Zachrich was a member of Team Forrest on the seventh season of The
Ultimate Fighter, and has also fought for King of the Cage, Xtreme Fighting Organization, Bellator, and Ultimate Victory Challenge, the latter of which he was
the inaugural Middleweight Champion.
</item 16>

<item 17>
Profiles cover seven boxers across Australia, Scotland, Canada, South Africa and England: Kevin “Bones” Kelly won Australian, state, PABA, WBU and Commonwealth
titles and challenged for WBA/WBO honors; Scott Dixon won Scottish, WBB, WBU and Commonwealth titles; Nedal Hussein won numerous Australian, regional and
Commonwealth titles and challenged Manny Pacquiao, Óscar Larios and Scott Harrison. Alain Bonnamie won WBC regional and Commonwealth titles; Guy
</item 17>

<item 18>
Guy Waters
super middleweight to 185+1/4 lb , i.e. cruiserweight.
</item 18>

<item 19>
Guy Waters
Guy "Arc Angel" Waters ( (1964--) 25 1964 (age (2017)-(1964)-((11)<(01)or(11)==(01)and(30)<(25)) ) ) is an Australian professional welter/light
middle/middle/super middle/light heavy/cruiserweight boxer of the 1980s, 1990s and 2000s who won the New South Wales State (Australia) light heavyweight title,
Australian light heavyweight title, Oriental and Pacific Boxing Federation (OPBF) light heavyweight title, Australasian Light Heavyweight Title, World Boxing
Federation (WBF) light heavyweight title, International Boxing Federation (IBF) Pan Pacific super middleweight title, Oriental and Pacific Boxing Federation
(OPBF) super middleweight title, and Commonwealth light heavyweight title, and was a challenger for the WBC light heavyweight title against Dennis Andries,
World Boxing Association (WBA) World light heavyweight title against Virgil Hill, World Boxing Council (WBC) cruiserweight title against Juan Carlos Gómez, and
Commonwealth super middleweight title against David Starie, his professional fighting weight varied from 167+1/2 lb , i.e.
</item 19>

<item 20>
Vitor Belfort
Vitor Vieira Belfort (] ; born April 1, 1977) is a Brazilian mixed martial artist currently competing in the Middleweight division of the Ultimate Fighting
Championship.

 He is the former UFC Light Heavyweight Champion, UFC 12 Heavyweight Tournament Champion, and the Cage Rage World Light Heavyweight Champion.

 As of June 16, 2017, he is the #11 contender in official UFC Middleweight rankings.
</item 20>
=== END ITEM id=5a36e90babe85ab8 ===
