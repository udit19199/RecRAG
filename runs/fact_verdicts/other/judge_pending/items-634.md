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

This file has 3 items.

=== ITEM id=6dd81c79703956de ===
Gold sentences and facts:
Sentence 0: Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.
  Fact 0.0: Adam Fox lived from 1883 to 1977.
  Fact 0.1: Adam Fox was a Canon.
  Fact 0.2: Adam Fox was the Dean of Divinity at Magdalen College, Oxford.
Sentence 1:  He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.
  Fact 1.0: Adam Fox was one of the first members of the Inklings.
  Fact 1.1: The Inklings was a literary group.
  Fact 1.2: The Inklings also included C.S. Lewis.
  Fact 1.3: The Inklings also included J.R.R. Tolkien.
Sentence 2: The Inklings was an informal literary discussion group associated with the University of Oxford, England, for nearly two decades between the early 1930s and late 1949.
  Fact 2.0: The Inklings was an informal literary discussion group.
  Fact 2.1: The Inklings was associated with the University of Oxford, England.
  Fact 2.2: The Inklings lasted for nearly two decades.
  Fact 2.3: The Inklings operated between the early 1930s and late 1949.

Retrieved items:
<item 1>
Syracuse Triad
The Syracuse Triad is the name given to the three women's sororities founded at Syracuse University.

 Alpha Phi was founded first in 1872 by 10 of the original 20 women admitted into Syracuse University.

 Gamma Phi Beta came along two years later in 1874 and with it came the term "sorority," which was coined at the time of its founding.

 (Prior to that, women's Greek-letter organizations used the term "women's fraternity," since no more appropriate term existed.)

 Alpha Gamma Delta completed the triad in 1904.
</item 1>

<item 2>
Colin Hardie
Colin Graham Hardie (16 February 1906 – 17 October 1998) was a British classicist and academic.

 From 1933 to 1936, he was Director of the British School at Rome.

 From 1936 to 1973, he was a Fellow of Magdalen College, Oxford, and a tutor in classics.

 In addition, from 1967 to 1973, he was the Public Orator of the University of Oxford.

 He was a member of the Inklings, an informal literary discussion group which included the likes of J. R. R. Tolkien and C. S. Lewis.
</item 2>

<item 3>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 3>

<item 4>
Roger Lancelyn Green
Roger (Gilbert) Lancelyn Green (2 November 1918 – 8 October 1987) was a British biographer and children's writer.

 He was an Oxford academic who formed part of the Inklings literary discussion group along with C. S. Lewis and J. R. R. Tolkien.
</item 4>

<item 5>
Litbits
Litbits is a literary discussion radio programme and podcast, hosted by academic Adam Smyth and literary journalist James Kidd.

 Guests on the programme have included Polly Russell, Paul Myerscough, Alex von Tunzelmann, Samantha Ellis, Jonathan Beckman, Hallie Rubenhold, Steve Rose, Joe
Brooker, Dennis Duncan, Dinah Roe, Giles Milton and Liane Strauss.

 Subjects covered include Rooms and Procrastination.
</item 5>

<item 6>
Charles Leslie Wrenn
Charles Leslie Wrenn (1895–1969) was a British scholar.

 He became Rawlinson and Bosworth Professor of Anglo-Saxon at the University of Oxford in 1945, the successor in the chair of J.R.R. Tolkien, and held the
position until 1963.

 Wrenn was a Fellow of Pembroke College, Oxford.

 He was also a member of the Oxford literary discussion group known as the "Inklings", which included C. S. Lewis and Tolkien.

 Some of the work published by Wrenn includes "The English Language" (1949), "A Study of Old English Literature" (1967)"," and "An Old English Grammar," written
with Randolph Quirk (1955, rev. 1957).

 His literary interests were primarily comparative literature and later poets including T. S. Elliot.
</item 6>

<item 7>
Adam Fox
Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.

 He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.

 Between 1938 and 1942 he was Professor of Poetry.

 Later he became Canon of Westminster Abbey and he is buried there in Poet's Corner.

 He was also Warden (Headmaster) of the famous Radley College.
</item 7>

<item 8>
Falmouth University
Falmouth University (Cornish: Pennskol Aberfala ) is a specialist University for the creative industries based in Falmouth and Penryn, Cornwall, England.

 Founded in 1902, it had previously been the Falmouth School of Art, Falmouth College of Art and Design and then Falmouth College of Arts until it received
taught degree-awarding powers, and the right to use the title "University College", in March 2005.

 In April 2008, University College Falmouth merged with Dartington College of Arts, adding a range of Performance courses to its portfolio.

 On 27 November 2012, a communication was released to the staff and students and local press that 'University College Falmouth is to be granted full university
status in a move that will further its ambition to become one of the top five arts universities in the world.'

 On 9 December 2012, the University College was officially granted full university status by the Privy Council.

 Falmouth University was judged by The Sunday Times to be the UK’s top arts university from 2015-2017.
</item 8>

<item 9>
Alpha Gamma
Alpha Gamma (ΑΓ) was an American collegiate fraternity.

 It was founded at Cumberland University in Lebanon, Tennessee in 1867.

 About 21 chapters developed, with prominent chapters at Washington & Jefferson College, Trinity University, Mercersburg College, Southwestern Presbyterian
University, Cumberland University, and the West Virginia University.

 The fraternity's badge consisted of a golden shield with a globe, six stars, and a pennant with "ΑΓ."
</item 9>

<item 10>
Inklings
The Inklings was an informal literary discussion group associated with the University of Oxford, England, for nearly two decades between the early 1930s and
late 1949.

 The Inklings were literary enthusiasts who praised the value of narrative in fiction and encouraged the writing of fantasy.
</item 10>

<item 11>
Lionel Snell
Ramsey Dukes is the current and most well-known pen name of Lionel Snell, a contemporary English magician, publisher and author on magic and philosophy.

 He has also under the pen names Lemuel Johnston.

 Angerford and Lea, Adamai Philotunus and Per Anum Ad Astra.

 His regular satirical column "The Satanist's Diary" was published in the magazine "Aquarian Arrow" during the 1980s and early 1990s under the pen name The Hon
Hugo C StJ l'Estrange and included a multitude of other pen names as contributors.
</item 11>

<item 12>
Eagle Street College
The Eagle Street College was an informal literary society established in 1885 at the home of James William Wallace in Eagle Street, Bolton, to read and discuss
literary works, particularly the poetry of Walt Whitman, (1819–91).

 The group subsequently became known as the Bolton Whitman Fellowship or Whitmanites.

 Its founder members were Wallace, Dr John Johnston and Fred Wild.

 The group held an annual 'Whitman Day' celebration around the 31 May which was the poet's birthday.
</item 12>

<item 13>
Tobe Levin
Tobe Levin Freifrau von Gleichen (*Feb 16, 1948), a multi-lingual scholar, translator, editor and activist, is an Associate of the Hutchins Center for African
and African American Research at Harvard University; a Visiting Research Fellow at the International Gender Studies Centre, Lady Margaret Hall, University of
Oxford; an activist against female genital mutilation (FGM) and professor of English Emerita at the University of Maryland, University College.

 Having received her PhD in 1979 from Cornell University, she is most known for combining her advocacy against FGM with her academic scholarship in comparative
literature.

 She has published peer-reviewed and popular articles and book chapters, edited four books, launched UnCUT/VOICES Press in 2009 and founded "Feminist Europa
Review of Books" (1998-2010).

 Her most notable works to date are "Empathy and Rage.

 Female Genital Mutilation in African Literature" and " Waging Empathy.

 Alice Walker, Possessing the Secret of Joy, and the Global Movement to Ban FGM."
</item 13>

<item 14>
We Are Poets
We Are Poets is a documentary film directed by Daniel Lucchesi and Alex Ramseyer-Bache.

 It follows six young poets from Leeds Young Authors performance poetry group in Leeds on their visit to the international Poetry Slam Competition in Washington
D.C, United States.

 It premièred at Europe's largest Documentary Film festival - Doc/Fest in Sheffield's Showroom Cinema on 11 June 2011, where it won the coveted Sheffield Youth
Jury Award.
</item 14>

<item 15>
John Whenham
John Whenham is an English musicologist and academic who specializes in early Italian baroque music.

 He earned both a Bachelor of Music and a Master of Music from the University of Nottingham, and a Doctor of Philosophy from the University of Oxford.

 He is a leading expert on the life and works of Claudio Monteverdi, and is the author of the books "Duet and Dialogue in the Age of Monteverdi" (Ann Arbor,
Michigan: University Microfilms International, 1982) "Monteverdi, 'Orfeo' " (London: Cambridge University Press, 1986), "Monteverdi, Vespers (1610)" (Cambridge
University Press, 1997), and "The Cambridge Companion to Monteverdi" (with Richard Wistreich, Cambridge University Press, 2007).

 For five years he was co-editor of the journal "Music & Letters".

 He currently serves on the board of the Birmingham Early Music Festival and is head of the music history department at the University of Birmingham.
</item 15>

<item 16>
Andrew Benjamin
Andrew Benjamin (born 1952, Australia) is an Australian philosopher.

 Currently he holds two academic posts: Distinguished Professor of Philosophy and the Humanities at Kingston University, London and Professor of Philosophy and
Jewish Thought in the Department of Philosophy and the Australian Centre for Jewish Civilization at Monash University, Melbourne, Australia.

 Benjamin first came to critical attention with his writings in continental philosophy, writing articles and editing books on the thinking of Martin Heidegger,
Theodor Adorno, Walter Benjamin, Julia Kristeva and Jean-François Lyotard.

 Benjamin has become involved in the field of architecture, to the extent that he has also taught in various schools of architecture in UK, US and Australia.
</item 16>

<item 17>
James F. Light
James F. Light was an American literary scholar, university vice president, and provost.

 During his academic career, he helped revive the works of satirist Nathanael West, with the first book length critical study of his work, "Nathanael West: An
Interpretive Study", (Northwestern Univ.

 Press, 1961).

 He was also the leading authority on John William De Forest, the early American realist whose work he critiqued in "John William De Forest" (Twayne Pub.,
1965), and he wrote extensively on J. D. Salinger, Robert Penn Warren and others.
</item 17>

<item 18>
University of Arizona
The University of Arizona (also referred to as U of A, UA, or Arizona) is a public research university in Tucson, Arizona, United States.

 Founded in 1885, the UA was the first university in the Arizona Territory.

 The university operates two medical schools (University of Arizona College of Medicine - Tucson and the University of Arizona College of Medicine - Phoenix)
and is affiliated with the region's only academic medical centers (Banner - University Medical Center Tucson and Banner - University Medical Center Phoenix).

 The university is also home to the James E. Rogers College of Law and numerous other nationally ranked graduate and professional schools.

 During the 2016–2017 academic year, there was a total enrollment of 43,625 students, including 34,072 undergraduates The University of Arizona is governed by
the Arizona Board of Regents.

 The University of Arizona is one of the elected members of the Association of American Universities (an organization of North America's premier research
institutions) and is the only representative from the state of Arizona to this group.
</item 18>

<item 19>
Richard W. Aldrich
Richard Warren Aldrich is an American neuroscientist who is currently the Karl Folkers Chair of Interdisciplinary Medical Research and Professor of Neurobiology
in the School of Biological Sciences at the University of Texas.

 Graduating from the University of Arizona with a BS in Biological Sciences (1975), Aldrich went on to earn a Ph. D. in Neuroscience from Stanford University
(1980).

 After completing a post-doctoral fellowship in physiology at Yale University under the direction of W. Knox Chandler and Charles F. Stevens, Aldrich was hired
to teach at Yale, instructing in the Department of Molecular Neurobiology.

 In 1985, Aldrich returned to Stanford to teach neurobiology and physiology, eventually serving as Chair of the Department of Molecular and Cellular Physiology
from 2001 to 2004.

 He was an Investigator in the Howard Hughes Medical Institute from 1990 until 2006.

 Aldrich's research has focused on the "molecular mechanisms of ion channel function and their role in electrical signaling."

 Aldrich has served as the President of the Society of General Physiologists and the Biophysical Society.
</item 19>

<item 20>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 20>
=== END ITEM id=6dd81c79703956de ===

=== ITEM id=9b9532f5bbd990ad ===
Gold sentences and facts:
Sentence 0: Vaugier appeared in Need for Speed : Carbon as Nikki . She is the girlfriend of the antagonist in the game ( love interest of the protagonist ) .
  Fact 0.0: Vaugier appeared in Need for Speed: Carbon as Nikki.
  Fact 0.1: Nikki is the girlfriend of the antagonist in Need for Speed: Carbon.
  Fact 0.2: Nikki is the love interest of the protagonist in Need for Speed: Carbon.
Sentence 1: Year Title Role Notes 2006 Need for Speed : Carbon Nikki Voice , Mo - Cap , & Likeness 2015 Dying Light Jade Mo - Cap 2015 Hellraid Maine , The Female Kin Voice
  Fact 1.0: The filmography table lists a 2006 role as Nikki in Need for Speed: Carbon, with notes Voice, Mo-Cap, & Likeness.
  Fact 1.1: The filmography table lists a 2015 role as Jade in Dying Light, with notes Mo-Cap.
  Fact 1.2: The filmography table lists a 2015 role as Maine, The Female Kin in Hellraid, with notes Voice.

Retrieved items:
<item 1>
The Divergent Series
Cast ( edit ) On March 11 , 2013 , it was announced that the roles of Tori , Christina , and Caleb had gone to Maggie Q , Zoë Kravitz , and Ansel Elgort ,
respectively . Ray Stevenson , Jai Courtney and Aaron Eckhart were announced to be in talks to join the cast on March 15 , 2013 , Stevenson and Courtney joined
the cast as Marcus Eaton and Eric , respectively . That same day , Miles Teller was cast as Peter . The studio 's announcement included a bit of casting news :
Mekhi Phifer will play Dauntless leader Max . Kate Winslet was announced to be in talks on January 24 , 2013 . Later it was confirmed that she would portray
Jeanine Matthews . Talking about playing the negative character for the first time , Winslet said , `` I 'm no idiot . The idea went through my head that I have
never played a baddie before , I was almost kind of surprised . '' Since Winslet joined the filming late , she used that distance from her co-stars to appear
aloof on the first day of her shoot .
</item 1>

<item 2>
Deadpool 2
Beetz began `` doing strength conditioning , so that 's like working out everyday '' when she got the role , for which she has to `` be shooting guns , I fight
and a lot of that movement is full body and physical . '' T.J. Miller as Weasel : Wilson 's best friend , the owner of a bar frequented by mercenaries . Brianna
Hildebrand as Negasonic Teenage Warhead : A teenage X-Man with the mutant power to detonate atomic bursts from her body , she is now a `` new level of X-Men ''
after being a trainee in the first film . Hildebrand felt that `` it 's cool that she 's grown and matured and she still has so much of this essence of a punk
kid '' from the first film , and added that the character would have a `` cooler '' costume in the sequel . Jack Kesy as Black Tom Cassidy : A mutant who can
manipulate energy through plants . Stefan Kapičić as the voice of Colossus : An X-Man with the mutant ability to transform his entire body into organic steel .
</item 2>

<item 3>
Emmanuelle Vaugier
She has an older brother , Jason Vaugier . Career ( edit ) Television ( edit ) Vaugier played the role of young , upstart model Maria Alcobar in a 1996 episode
of Highlander : The Series . In 2004 , she played Lindsey Kellogg on the short - lived Fox Television series North Shore . She has also had guest - star spots
on Veronica Mars , Supernatural , The Outer Limits , Higher Ground , Andromeda , and Charmed . She also appeared in the Emmy Award nominated miniseries The
Beach Boys : An American Family where she portrayed Mike Love 's wife , Suzanne . Vaugier also completed a starring role in MOW Veiled Truth for the Lifetime
Network . She is also known for her role during the first two seasons of One Tree Hill , as Nicki , Jake 's ( Bryan Greenberg ) ex-girlfriend and mother to
their child , Jenny . From 2005 - 2015 , Vaugier guest starred in Twelve episodes of CBS 's hit sitcom Two and a Half Men as Mia , a ballet teacher with whom
Charlie Harper fell in love and almost married .
</item 3>

<item 4>
The Divergent Series
`` I wanted to break it and say , ' It 's OK , I 'm really fun . I promise . ' But I thought , just for today , I 'd let them think that I am a complete bitch .
'' On March 25 , 2013 , Ben Lamb was cast as Edward , Ben Lloyd - Hughes as Will , and Christian Madsen as Al . In April 2013 , Ashley Judd and Tony Goldwyn
joined the cast as Natalie and Andrew Prior , Beatrice 's parents . In 2014 , the cast for the second film was announced . On May 12 , 2014 , it was announced
that Octavia Spencer joined the cast as Amity representative Johanna Reyes . Late May 2014 , Suki Waterhouse and Jonny Weston were cast as Marlene and Edgar
respectively . Early June 2014 , Stephanie Leigh Schlund announced that she was cast in the film as a member of the Amity , and Naomi Watts and Daniel Dae Kim
joined the cast as Evelyn Johnson and Jack Kang . On June 9 , 2014 , Rosa Salazar joined the cast as Lynn .
</item 4>

<item 5>
Emmanuelle Vaugier
She is the girlfriend of the antagonist in the game ( love interest of the protagonist ) . Filmography ( edit ) Film ( edit ) Year Title Role Notes 1998
Hysteria Veronica Bloom 1999 Shapeshifter Anika 1999 The Fear : Resurrection Jennifer 2000 My 5 Wives Sarah 2000 The Sculptress Sylvie 2001 Mindstorm Tracy
Wellman 2001 Wishmaster 3 : Beyond the Gates of Hell Elinor Smith Direct to video 2001 Ripper Andrea `` Andy '' Carter 2001 Suddenly Naked Lupe Martinez 2002 40
Days and 40 Nights Susie 2003 Secondhand Lions Jasmine 2003 Water 's Edge Rae Butler 2005 House of the Dead II Dr.
</item 5>

<item 6>
The Dukes of Hazzard (film)
The characters are now campus security officers , who give a warning to the Duke boys for driving too slowly . Paul Soter appears as TV newsman Rick Shakely ,
who is reporting from the Hazzard Road Rally . Charlie Finn , who played a dimwitted fast - food employee in Super Troopers , appears as a dimwitted geology
student who assists the Duke boys with the coal samples . Other notable cameos During the bar - fight scene , Indy - car driver A.J. Foyt IV appears as himself
. Bloopers roll under the ending credits , one of which features Rip Taylor interrupting the bedroom scene with Luke and the two college girls . Taylor had
previously appeared with Knoxville in Jackass : The Movie . Production ( edit ) Stunts ( edit ) Knoxville said he was initially reluctant to take on the role ,
but was persuaded by script changes and the presence of Dan Bradley as stunt coordinator and second unit for the car chase scenes . Knoxville praised him ,
saying , `` everyone in Hollywood wants Dan Bradley to shoot their car stuff '' . Locations ( edit ) The majority of the film was shot in and around Clinton ,
Louisiana .
</item 6>

<item 7>
Deadpool 2
Harris was not wearing a helmet because the character she was portraying , Domino , does not wear one in the scene , and there had not been time since she
joined the film to create one for her to fit underneath the Domino wig . She had two full days of rehearsing the stunt as well as five more attempts on the day
of the accident . Veteran stunt double Melissa Stubbs had been available and willing to do the stunt , but the inexperienced Harris was preferred due to her
skin color being a match for Beetz . This decision was criticized by multiple stunt professionals , with many noting that Harris ' experiences racing
motorcycles did not necessarily qualify her as an able stunt performer . Production on the film was shut down immediately after the incident , but resumed two
days later . With this news also came reports that the film 's crew were `` enduring very long hours '' and were `` exhausted by the schedule '' , with a member
of the studio confirming that some days had gone beyond the scheduled 12 -- 13 hours filming , up to 15 -- plus hours .
</item 7>

<item 8>
Emmanuelle Vaugier
Alexandra `` Nightingale '' Morgan 2005 Saw II Addison Corday 2007 Unearthed Sheriff Annie Flynn 2007 Saw IV Addison Corday 2008 Blonde and Blonder Cat 2008
Bachelor Party 2 : The Last Temptation Eva Direct to video 2008 Far Cry Valerie Cardinal 2009 Dolan 's Cadillac Elizabeth Mirrors 2 Elizabeth Reigns Direct to
video Hysteria Jennifer A Nanny for Christmas Ally Leeds 2011 Where the Road Meets the Sun Lisa 2011 French Immersion Jennifer Yates 2012 Stolen Child Amanda
Direct to video 2013 Absolute Deception Rebecca 2013 Susie 's Hope Donna Smith Lawrence 2014 Teen Lust Shelley 2014 Saul : The Journey to Damascus Mary
Magdalene 2015 My Stepdaughter Jill 2016 Destruction : Los Angeles Margot Taylor Television ( edit ) Year Title Role Notes 1995 A Family Divided Rosalie Frank
TV movie 1995 Highlander : The Series Maria Alcobar Episode 4.10 : `` Chivalry '' Madison Noella D'Angelo Recurring role ;
</item 8>

<item 9>
Most Wanted (TV pilot)
Delroy Lindo as Dominic Fortune : A `` rogue adventurer with a wealth of resources '' who agrees to protect Morse and Hunter . Fernanda Andrade as Christina
Santos : A `` tough - as - nails woman of mystery '' and Fortune 's niece . She helps Fortune aide Morse and Hunter while furthering their own agenda . Santos
has history with Hunter that would have been explored throughout the series , with Andrade adding that she also has `` these really special skills . She just
kind of knows how to work things , like weapons and cars . '' Oded Fehr as a `` well - known character '' from the comics , who exudes a `` villainous charm ''
and is `` a force to be reckoned with '' for Morse and Hunter . Guests ( edit ) Mckenna Grace as Zoe Abel Laura Allen as Olivia Damon Dayoub Production ( edit )
Development ( edit ) At San Diego Comic - Con International 2011 , head of Marvel Television Jeph Loeb announced the series Mockingbird was in development at
ABC Family .
</item 9>

<item 10>
Krysten Ritter
The The Last International Playboy Ozzy 2008 27 Dresses Gina the goth 2008 What Happens in Vegas Kelly 2009 Glock Beretta Short film 2009 Confessions of a
Shopaholic Suze Cleath - Stuart She 's Out of My League Patty How to Make Love to a Woman Lauren 2011 Killing Bono Gloria 2011 Life Happens Kim Also writer and
co-producer 2011 Margaret Shopgirl 2012 BuzzKill Nicole 2012 Vamps Stacy Daimen 2012 Refuge Amy 2014 Listen Up Philip Melanie 2014 Veronica Mars Gia Goodman
2014 Asthma Ruby 2014 Search Party Christy 2014 Big Eyes DeAnn 2017 Hero , The The Hero Lucy Television ( edit ) Year Title Role Notes Whoopi Brynn Episode : ``
The Squatters '' One Life to Live Kay 4 episodes Law & Order Tracy Warren Episode : `` Everybody Loves Raimondo 's '' Tanner on Tanner Saleswoman 2 episodes
2005 Jonny Zero Quinn Episode : `` Pilot '' 2005 -- 2006 Veronica Mars Gia Goodman Recurring role ; 8 episodes 2006 Bedford Diaries ,
</item 10>

<item 11>
Emmanuelle Vaugier
10 : `` Chivalry '' Madison Noella D'Angelo Recurring role ; 9 episodes The Halfback of Notre Dame Esmerelda TV movie Home Song Cheerleader TV movie The Limbic
Region Jennifer Lucca - age 21 TV movie 1997 Breaker High Monette Episode 1.11 : `` Chateau L'Feet J'mae '' 1997 Police Academy : The Series Sally Episode 1.03
`` Put Down That Nose '' 1997 Ninja Turtles : The Next Mutation Episode 1.12 : `` Turtles ' Night Out '' 1998 First Wave Esther Episode 1.07 : `` Lungfish ''
1998 Dead Man 's Gun Rose Harris Episode 2.10 : `` The Pinkerton '' 1998 -- 99 The Outer Limits Shal ; Lisa Dobkins Episode 4.08 : `` Rite of Passage '' ;
Episode 5.05 : `` The Other Side '' 1999 Viper Mitzi / Olga Episode 3.11 : `` Best Seller '' 1999 Assault on Death Mountain French Woman TV movie 1999 Seven
Days Princess Lisette D'Arcy Episode 2.
</item 11>

<item 12>
Deadpool 2
Principal photography began in Vancouver on June 26 , under the working title Love Machine . Jonathan Sela served as cinematographer for the film . At the end
of June , Reynolds revealed that Julian Dennison had been cast in the film . The next month , T.J. Miller said that he found the sequel to be funnier than the
first film , and that `` it 's not going to be the same movie in a different location ( like The Hangover Part II ) . It 's got different stakes , different
things happen , some pretty tragic , dark shit happens in the first part of the film , in the beginning , and the rest of the film is kind of dealing with that
. '' By then , Kapičić had been working with Leitch on the set , and expected to continue contributing to Colossus through to April 2018 . On August 14 , stunt
woman Joi `` SJ '' Harris died in a motorcycle accident after losing control and crashing into Shaw Tower . Harris , the first African - American female
professional road racer , was working on the film as a stunt performer for the first time and had only joined the production a week before .
</item 12>

<item 13>
Emmanuelle Vaugier
She appeared in the film 40 Days and 40 Nights , which starred Josh Hartnett . She had starring roles in Suddenly Naked , in which she plays a Latin pop
sensation ; the TV - movie Mindstorm , a science - fiction thriller ; and Ripper , a psychological thriller about students who mysteriously disappear after
enrolling in a class about serial killers . She stars also in the sequel to Mirrors , which is directed by Victor Garcia . Maxim magazine featured her on the
cover of the February 2006 issue in the United States . Three months later , she landed spot # 31 on their annual Hot 100 list . Games ( edit ) Vaugier appeared
in Need for Speed : Carbon as Nikki . She is the girlfriend of the antagonist in the game ( love interest of the protagonist ) .
</item 13>

<item 14>
Emmanuelle Vaugier
Stine 's The Haunting Hour Abigail Episode 1.06 : `` The Red Dress '' 2011 Killer Mountain Kate TV movie 2012 It 's Christmas , Carol ! Carol Huffman TV movie
2013 The Mentalist Melissa Enfield Episode 5.16 : `` There Will Be Blood '' 2013 Clara 's Deadly Secret Helen TV movie 2013 Hidden Away Alexandra Cole /
Stephanie Bennett TV movie 2015 My Stepdaughter Jill TV movie 2015 Mistresses Niko Recurring role ; 6 episodes 2016 Love In Paradise Heather Twain TV movie 2016
Stranger in the House Jade TV movie 2016 His Double Life Linda TV movie 2016 Love in the Vineyard ( Heart Felt ) Molly TV movie 2017 Rogue Regan Recurring role
; 7 episodes 2017 Washed Away Gabrielle Video Games ( edit ) Year Title Role Notes 2006 Need for Speed : Carbon Nikki Voice , Mo - Cap , & Likeness 2015 Dying
Light Jade Mo - Cap 2015 Hellraid Maine , The Female Kin Voice References ( edit ) Jump up ^ `` Archived copy '' .
</item 14>

<item 15>
Sheila Carter
Snapper Foster Sam Gibson Diego Guittierez Nathan Hastings Jana Hawkes J.T. Hellstrom Juliet Helton Brittany Hodges Cole Howard Diane Jenkins Mamie Johnson
Leanna Love Ronan Malloy Dylan McAvoy Tucker McCall Ryan McNeil Tyler Michaelson Amber Moore Adam Newman Cassie Newman Cassandra Rawlins Gina Roma Daniel
Romalotti Danny Romalotti Luca Santori Deacon Sharpe Marisa Sierras Rex Sterling Heather Stevens Grace Turner Angelina Veneziano Ian Ward Sage Warner Nina
Webster Patty Williams Ricky Williams Hope Wilson Drucilla Winters Malcolm Winters Olivia Winters Character lists 1970s 1980s 1990s 2000s 2011 2012 2013 2014
2015 2016 2017 Newman family Abbott family Chancellor family Barber / Winters family The Bold and the Beautiful Current characters Maya Avant Nicole Avant
Sheila Carter Zende Dominguez Pamela Douglas Eric Forrester Ivy Forrester Rick Forrester Ridge Forrester R.J.
</item 15>

<item 16>
Deadpool 2
`` ' Deadpool 2 ' Stunt Crash Victim ID 'd As First African - American Female Pro Road Racer ; Director & Fox `` Deeply Saddened '' -- Update `` . Deadline.com
. Archived from the original on August 15 , 2017 . Retrieved August 15 , 2017 . ^ Jump up to : Patten , Dominic ; Busch , Anita ( August 15 , 2017 ) . `` '
Deadpool 2 ' To Start Production 48 Hours After Stunt Driver Killed '' . Deadline.com . Archived from the original on August 16 , 2017 . Retrieved August 16 ,
2017 . Jump up ^ Johnson , Scott ( August 16 , 2017 ) . `` ' Deadpool 2 ' Motorcycle Death Leaves Stunt Community Asking Tough Questions '' . Deadline.com .
Archived from the original on August 17 , 2017 . Retrieved August 17 , 2017 . Jump up ^ Reynolds , Ryan ( @ VancityReynolds ) ( August 1 , 2017 ) .
</item 16>

<item 17>
Deadpool 2
Director David Leitch called the dynamic between Cable and Deadpool `` sort of classic buddy - cop fare '' , and compared them to the characters portrayed by
Nick Nolte and Eddie Murphy , respectively , in 48 Hrs. ( 1982 ) . Brolin signed a four - film deal to play the character , and described his appearance here as
just the introduction for the character , with `` three more movies to reveal more . '' Morena Baccarin as Vanessa : An escort and Wilson 's fiancée . Julian
Dennison as Russell : A young mutant being hunted by Cable . Dennison was the only actor that the creative team considered for the role , with Russell `` sort
of a tailor - made character '' for the actor . Zazie Beetz as Neena Thurman / Domino : A mercenary with the mutant ability to manipulate luck , who joins
Deadpool 's X-Force team . Leitch described the film 's version of the character as Beetz ' own `` real fun interesting take '' .
</item 17>

<item 18>
Krysten Ritter
Ritter described her character Carol , Lily 's sister , as `` the outcast '' , and `` an ' 80s Sunset Strip rocker '' to Access Hollywood . The series was not
picked up by the network for the 2009 -- 10 season . Ritter co-starred as Jane Margolis on the second season of AMC 's drama series Breaking Bad , and starred
in the film How to Make Love to a Woman ( 2009 ) , based on a best - selling book by adult film star Jenna Jameson . She also co-starred with Jason Behr in the
independent film The Last International Playboy ( 2009 ) , as Ozzy , a drug addict . Ritter sold a television pilot that she wrote based on her experiences as a
model , named Model Camp . She appeared in the comedy web series Woke Up Dead in 2009 , playing Cassie alongside Jon Heder as Drex . In 2010 , Ritter starred in
the television series Gravity alongside Ivan Sergei , Ving Rhames , and Rachel Hunter , playing the sharp and quirky Lily . The Starz comedy - drama centers on
a group of out - patient suicide survivors .
</item 18>

<item 19>
8 Mile (film)
Mekhi Phifer as Future , Jimmy 's closest friend and the rap battle host Brittany Murphy as Alex Latourno , Jimmy 's love interest Kim Basinger as Stephanie ,
Jimmy and Lily 's mother Anthony Mackie as Papa Doc Michael Shannon as Greg Buehl , Stephanie 's boyfriend Eugene Byrd as Wink Evan Jones as Cheddar Bob , Jimmy
's friend Omar Benson Miller as Sol George , Jimmy 's friend and Iz 's brother De'Angelo Wilson as DJ Iz , Jimmy 's friend and Sol 's brother Taryn Manning as
Janeane , Jimmy 's ex-girlfriend Proof as Lil ' Tic Xzibit as Mike ( Male Lunch Truck Rapper ) Craig Chandler as Paul Obie Trice as Male parking lot rapper
Chloe Greenfield as Lily , Jimmy 's sister John Singleton as Bouncer Miz Korona as Vanessa ( Female Lunch Truck Rapper ) Brandon T. Jackson ( uncredited ) as a
Chin Tiki club - foe Music ( edit ) Main article : Music from and Inspired by the Motion Picture 8 Mile Music from and Inspired by the Motion Picture 8 Mile is
the soundtrack to 8 Mile .
</item 19>

<item 20>
Krysten Ritter
She also played the first iteration of Allison Stark on the Fox sitcom ' Til Death ( which eventually had four actresses play that role through its run ) .
Ritter at the premiere of 27 Dresses in January 2008 Ritter continued working in film , often cast as the best friend of the lead character . In 2008 , she had
supporting roles in the romantic comedies What Happens in Vegas and 27 Dresses . She co-starred in the 2009 film Confessions of a Shopaholic as Suze , the best
friend of Isla Fisher 's character . Ritter spent three months shooting She 's Out of My League in Pittsburgh in 2008 . She played Patty , the cynical best
friend of Alice Eve 's character Molly . Ritter was cast as a young Carol Rhodes in an episode of The CW 's teen drama series Gossip Girl titled `` Valley Girls
'' , which aired May 11 , 2009 . The episode was a backdoor pilot for a proposed spin - off series of the same title , set in 1980s Los Angeles , that would
chronicle the teenage years of the character Lily van der Woodsen .
</item 20>
=== END ITEM id=9b9532f5bbd990ad ===

=== ITEM id=28545d19caea1794 ===
Gold sentences and facts:
Sentence 0: In every High Court , there is a Chief Justice and many other judges whose number is defined by the President of India .
  Fact 0.0: Every High Court has a Chief Justice.
  Fact 0.1: Every High Court has many other judges.
  Fact 0.2: The number of other judges in a High Court is defined by the President of India.

Retrieved items:
<item 1>
Indian High Courts Act 1861
It exercises the power of superintendence and control over all courts and tribunals throughout the territory except the military tribunals . Judicial tenure and
seniority ( edit ) Under § 5 of the Act , judges served at the pleasure of Her Majesty . The chief justice had precedence over judges , whereas judges had
seniority based on appointment . Under § 14 , the chief justice had the power to form divisions of two or more judges to hear cases . Jurisdiction ( edit )
Under article 9 of the Act , each High Court had `` all such powers and authority for and in relation to the administration of justice '' including original and
appellate jurisdiction over civil , criminal , admiralty , vice-admiralty , testamentary , intestate , and matrimonial matters . References ( edit ) Jump up ^
`` Indian High Courts Act 1861 '' . GKToday. 2011 - 10 - 17 . Retrieved 2017 - 03 - 20 . Jump up ^ Criminal Justice India Series : Punjab , 2002 . Allied
Publishers . 2002 . p. 233 .
</item 1>

<item 2>
Indian High Courts Act 1861
Contents ( hide ) 1 Abolishing Existing Courts 2 Qualifications of High Court Judges 3 Judicial Tenure and Seniority 4 Jurisdiction 5 References Abolishing
existing Courts ( edit ) The Act abolished the Supreme Courts at Calcutta , Madras , and Bombay ; the Sadar Diwani Adalat and the Sadar Nizamat Adalat at
Calcutta ; Sadar Adalat and Faujdari Adalat at Madras ; Sadar Diwani Adalat and Faujdari Adalat at Bombay ( § 8 ) . Qualifications of High Court judges ( edit )
Each High Court could consist of a chief justice and up to 15 judges . Under § 3 of the Act , judges could be selected from barristers ( with 5 years of
experience ) , civil servants ( with 10 years of experience including 3 years as a zillah judge ) , judges of small cause courts or sudder ameen ( with 5 years
of experience ) , or pleaders of lander courts or High Courts ( with 05 years of experience ) .
</item 2>

<item 3>
List of Justices of the Supreme Court of Sri Lanka
List of justices of the Supreme Court of Sri Lanka - wikipedia List of justices of the Supreme Court of Sri Lanka Jump to : navigation , search Shirani
Bandaranayake was the 43rd Chief Justice of Sri Lanka and the first and only woman to hold the position . List of Justices of the Supreme Court of Sri Lanka In
this list , justices are placed in the order in which they took the judicial oath of office and thereby started their term of office . While many of the
justices ' positions prior to appointment are simply listed as `` lawyer '' , many had part - time positions , such as teaching , or acted as counsel to various
levels of government . Contents ( hide ) 1 Justices 2 See also 3 Notes 4 References 5 Bibliography Justices ( edit ) † Denotes current justices Began as
Provisional or Acting Puisne Justice ♠ Tenure demoted to de facto † Died in office No .
</item 3>

<item 4>
List of Justices of the Supreme Court of Sri Lanka
Jump up ^ Current to most recent page update . Bibliography ( edit ) Amerasinghe , A.R.B. ( 1986 ) . The Supreme Court of Sri Lanka : the first 185 years .
Ratmalana , Sri Lanka : Sarvodaya Book Pub . Services . ISBN 955599000X . ( hide ) Supreme Court of Sri Lanka The Court Decisions Procedure History Court
Building Current membership Chief Justice Kanagasabapathy Sripavan Puisne Justices Priyasath Dep Eva Wansundera Buwaneka Aluwihare Sisira De Abrew Priyantha
Jayawardena Upaly Abeyratne Anil Goonaratne K.T.
</item 4>

<item 5>
Indian High Courts Act 1861
Qualifications for the Judges ( a ) He should be a citizen of India . ( b ) He should have been ( I ) a judge for 10 years of Subordinate court under the
Judicial Service of the State or ( ii ) an Advocate for 10 years in a High Courts in India ( Article 217 ) . Tenure : Originally the age of the retirement of
the judges of the High Courts was fixed at 60 but it was raised to 62 in 1963 according to the 15th amendment of the Constitution . Removal of the Judges : A
judge may leave his office by resigning . He will send his letter of resignation to the President . His office would be considered to have been vacated if he is
appointed as a judge of the Supreme Court or is transferred to some other High Court . A judge of a High Court may also be removed like a judge of the Supreme
Court . A judge of High Court may be removed by the President if the Parliament passes a motion against him by an absolute majority and 2 / 3rd majority of the
members present and voting , both the Houses sitting separately .
</item 5>

<item 6>
Justice of the peace
Majesty 's Courts and Tribunals Service Judges ' Council Civil and family courts ( show ) Supreme Court of the United Kingdom Privy Council Court of Appeal
Master of the Rolls Court of Appeal judge High Court of Justice President of the Queen 's Bench President of the Family Division Chancellor of the High Court
High Court judge County courts List of county court venues County Court Business Centre District judge Family Court Court of Protection Court of Chivalry
Criminal courts ( show ) Supreme Court of the United Kingdom Court of Appeal Lord Chief Justice Court of Appeal judge High Court of Justice President of the
Queen 's Bench High Court judge Crown Court List of Crown Court venues Circuit judge Recorder Magistrates ' courts District judge Justice of the Peace / Lay
magistrates Criminal prosecution ( show ) Attorney General Director of Public Prosecutions Crown Prosecution Service Legal profession ( show ) Bar Council
Barrister Law Society of England and Wales Solicitor Solicitor Advocate Main article : Magistrate ( England and Wales ) A magistrates ' court in England and
Wales is composed of a bench of ( usually three ) JPs or magistrates , who dispense summary justice : that is they decide on offences which carry up to six
months in prison ,
</item 6>

<item 7>
President of the United States
Administrative powers Suffice it to say that the President is made the sole repository of the executive powers of the United States , and the powers entrusted
to him as well as the duties imposed upon him are awesome indeed . William Rehnquist , Nixon v. General Services Administration , 433 U.S. 425 ( 1977 ) (
dissenting opinion ) The president is the head of the executive branch of the federal government and is constitutionally obligated to `` take care that the laws
be faithfully executed '' . The executive branch has over four million employees , including members of the military . Presidents make numerous executive branch
appointments : an incoming president may make up to 6,000 before taking office and 8,000 more while serving . Ambassadors , members of the Cabinet , and other
federal officers , are all appointed by a president with the `` advice and consent '' of a majority of the Senate . When the Senate is in recess for at least
ten days , the president may make recess appointments . Recess appointments are temporary and expire at the end of the next session of the Senate . The power of
a president to fire executive officials has long been a contentious political issue .
</item 7>

<item 8>
List of Justices of the Supreme Court of Sri Lanka
908 -- Gopallawa 128 Joe Weereratne 1 January 1974 -- -- -- Gopallawa 129 Arulampalam Vythialingam 1 January 1974 -- -- -- Gopallawa 130 Noel Tittawela 1
January 1974 -- -- -- Gopallawa 131 Suppiah Sharvananda Northern 1923 - 2007 1 January 1974 -- 1988 29 October 1984 -- 1988 Gopallawa Colombo Law College
University of London 132 Somaratne Walpita 1 January 1974 -- -- -- Gopallawa 133 Wilmot Gunasekera 2 May 1974 -- -- -- Gopallawa 134 Barnes Ratwatte II 1918 -
2004 2 December 1974 -- ?
</item 8>

<item 9>
List of Justices of the Supreme Court of Sri Lanka
450 -- Rajapaksa Sri Lanka Law College President of the Court of Appeal of Sri Lanka Sarath de Abrew 1953 -- 2016 7 May 2014 -- January 2016 -- -- Rajapaksa Sri
Lanka Law College Judge of the Court of Appeal Priyantha Jayawardena † 7 May 2014 -- present -- 7003145000000000000 ♠ 1,450 -- Rajapaksa Sri Lanka Law College
University of Aberdeen Upali Abeyratne † 17 December 2014 -- present -- 7003122600000000000 ♠ 1,226 -- Rajapaksa Judge of the Court of Appeal Anil Goonaratne †
30 January 2015 -- present -- 7003118200000000000 ♠ 1,
</item 9>

<item 10>
List of Justices of the Supreme Court of Sri Lanka
Kulatunge -- -- -- G.P.S. de Silva -- 1991 -- 1999 Sarath N. Silva 1995 -- 16 September 1999 16 September 1999 -- 7 June 2009 3,552 Kumaratunga Sri Lanka Law
College University of Brussels President of the Court of Appeal of Sri Lanka Shirani Bandaranayake North Western 1958 - 30 October 1996 -- 13 January 2013 28
January 2015 -- 29 January 2015 18 May 2011 -- 13 January 2013 28 January 2015 -- 29 January 2015 5,919 + 1 606 + 1 Kumaratunga University of Colombo University
of London Lawyer C.V. Vigneswaran Western 1939 - March 2001 -- October 2004 -- -- Kumaratunga University of Ceylon Ceylon Law College Judge of the Court of
Appeal Asoka de Silva 1946 - 1 August 2001 -- 17 May 2011 8 June 2009 -- 17 May 2011 3,
</item 10>

<item 11>
Indian High Courts Act 1861
The High Court of a State is the highest court of the State and all other courts of the State work under it . Normally there is one High Court in every State
but there can be only one High Court for two or more States as well , according to the constitution . There is one High Court at Chandigarh for Punjab , Haryana
and Union Territory of Chandigarh . Similarly there is one High Court at Guwahati which serves Assam , Arunachal Pradesh , Mizoram and Nagaland . Composition :
In every High Court , there is a Chief Justice and many other judges whose number is defined by the President of India . Appointment of the Judges : The Chief
Justice of a High Court is appointed by the President with the consultation of the Chief Justice of the Supreme Court and the Governor of the State . The other
judges are appointed by the will of President , Governor and the Chief Justice of High Court . Qualifications for the Judges ( a ) He should be a citizen of
India .
</item 11>

<item 12>
List of Justices of the Supreme Court of Sri Lanka
Imam Central 9 January 2009 -- 20 February 2013 -- 1,503 -- Rajapaksa Judge of the Court of Appeal R.K.S. Suresh Chandra 17 June 2010 -- -- -- Rajapaksa Sathya
Hettige 10 July 2011 -- 18 April 2014 -- 1,013 -- Rajapaksa University of Colombo President of the Court of Appeal of Sri Lanka Priyasath Dep † 10 July 2011 --
present 02 March 2017 - present -- 7003248200000000000 ♠ 2,482 -- Rajapaksa University of Colombo International Institute of Social Studies Solicitor General of
Sri Lanka Eva Wansundera † North Western 7 July 2012 -- present -- 7003211900000000000 ♠ 2,
</item 12>

<item 13>
Indian High Courts Act 1861
Salary : The pay of the Chief Justice of a High Court is rupees 90,000 / - per month and that of the other judges is rupees 85,000 / - per month . Powers and
Functions Original Jurisdiction : The original jurisdiction of the High Court is restricted . ( a ) Every High Court under Article 226 is empowered to issue
writs , orders , directions including writs in the nature of Habeas Corpus , Mandamus , Prohibition , Quo - warranto and Certiorari or any of them to any person
or authority with in its territory for the enforcement of the Fundamental Rights and for any other purpose . ( b ) The original jurisdiction of High Court
extends to matters of admiralty , matrimonial , contempt of court and cases ordered to be transferred to High Court by lower court . ( c ) The High Courts of
Mumbai , Kolkata and Chennai have original jurisdiction on hearing straightway cases involving the Christians and Parsies . ( d ) The High Courts of Mumbai ,
Kolkata and Chennai exercise original civil jurisdiction when the amount involved is more than two thousand rupees .
</item 13>

<item 14>
List of Justices of the Supreme Court of Sri Lanka
University of San Diego School of Law President of the Court of Appeal of Sri Lanka Andrew Somawansa North Western 28 May 2006 -- October 2008 -- -- Rajapaksa
University of Ceylon University of Nevada President of the Court of Appeal of Sri Lanka Jagath Balapatabendi Southern -- -- -- Rajapaksa Ceylon Law College
Judge of the Court of Appeal Kanagasabapathy Sripavan † 1952 -- 27 March 2008 -- present 30 January 2015 -- 28 February 2017 7003368200000000000 ♠ 3,682
7003118200000000000 ♠ 1,182 Rajapaksa Sri Lanka Law College Judge of the Court of Appeal P.A. Ratnayake 2 May 2008 -- 15 February 2013 -- 7003175100000000000 ♠
1,751 -- Rajapaksa University of Brussels Chandra Ekanayake November 2008 -- 2016 -- -- Rajapaksa Sri Lanka Law College President of the Court of Appeal of Sri
Lanka S.I.
</item 14>

<item 15>
List of Justices of the Supreme Court of Sri Lanka
9 January - 5 June 1888 ) Jump up ^ On leave ( 25 November 1890 - February 1891 ) Jump up ^ Acting Justice ( 12 May 1903 -- 28 November 1910 ) References ( edit
) Jump up ^ Amerasinghe , A. Ranjit B ( 1986 ) , The Supreme Court of Sri Lanka : the first 185 years , Sarvodaya Book Pub . Services , ISBN 978 - 955 - 599 -
000 - 4 Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^
Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most
recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update
. Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update .
</item 15>

<item 16>
List of Justices of the Supreme Court of Sri Lanka
576 708 Kumaratunga University of Peradeniya University of Colombo University of Illinois at Urbana -- Champaign President of the Court of Appeal of Sri Lanka
Nihal Jayasinghe 19 February 2003 -- 29 February 2008 -- 1,836 -- Kumaratunga University of Colombo Judge of the Court of Appeal Nimal Dissanayake -- 23 April
2008 -- -- Kumaratunga Shiranee Tilakawardane 19 February 2003 - 5 April 2014 -- 1,901 -- Kumaratunga Sri Lanka Law College President of the Court of Appeal of
Sri Lanka Nimal Gamini Amaratunga January 2005 -- March 2014 -- -- Kumaratunga University of Colombo International Maritime Law Institute Judge of the Court of
Appeal Saleem Marsoof February 2005 -- 2014 -- -- Kumaratunga University of Colombo ,
</item 16>

<item 17>
Indian High Courts Act 1861
Appellate Jurisdiction : The appellate jurisdiction of the High Courts extends so : ( a ) The High Court can hear appeals in civil cases if the amount involved
in the case is at least Rs. 5000 . ( b ) The High Court in criminal cases hears the appeal in which the accused has been sentenced to four years imprisonment by
the Sessions Judge . v ( c ) The death sentence awarded by Sessions Judge is subject to approval by the High Court . ( d ) The High Court hear the cases
involving interpretation of the Constitution or Law . ( e ) The High Court hears the cases on income tax , sales tax etc . Power of Judicial Review : The States
High Courts like the Supreme Court has the power of Judicial Review . A High Court has the power to strike down any law of the State or any order of the
executive if it violates any provision of the constitution or curtails or takes any of the Fundamental Rights of the people . Administrative and Supervisory
Power : The State High Court performs many administrative functions within its Territorial Jurisdiction .
</item 17>

<item 18>
List of Justices of the Supreme Court of Sri Lanka
182 -- Sirisena Sri Lanka Law College University of Exeter Judge of the Court of Appeal Kankanithanthri Chitrasiri † 3 December 2015 -- present --
7002875000000000000 ♠ 875 -- Sirisena University of Sri Lanka Queen Mary University of London Judge of the Court of Appeal Nalin Perera † 3 March 2016 --
present -- 7002784000000000000 ♠ 784 -- Sirisena Judge of the Court of Appeal Prasanna Sujeewa Jayawardena † 16 June 2016 -- present -- 7002679000000000000 ♠
679 -- Sirisena University of Colombo Judge of the Court of Appeal See also ( edit ) List of Chief Justices of Sri Lanka List of Justices of the Supreme Court
of Sri Lanka by court composition Notes ( edit ) Jump up ^ Provisional Chief Justice Jump up ^ On leave ( 1 January - 28 April 1871 ) Jump up ^ Acting Chief
Justice ( 1 - 10 October 1879 ,
</item 18>

<item 19>
List of Justices of the Supreme Court of Sri Lanka
Justice of the Straits Settlements 35 George Henry Withers -- -- -- 36 Dodwell Browne -- -- -- 37 Fredrick Charles Moncrieff 4 April 1900 -- -- -- 38 Henry
Lorentz Wendt 15 October 1901 -- 28 November 1910 -- -- 39 John Page Middleton 28 January 1902 -- 1912 -- -- Puisine Judge of the Supreme Court of Cyprus 40
Charles Layard Western 26 April 1902 -- 18 June 1906 26 April 1902 -- 18 June 1906 1,514 1,514 41 Joseph Richard Grenier 28 November 1910 -- 1912 -- -- 42
Alexander Wood Renton 3 September 1905 -- 1918 22 August 1914 - 1918 -- 43 Alfred George Lascelles England 1 May 1911 -- 1914 1 May 1911 -- 1914 -- 44 Joseph
Turner Hutchinson England 23 October 1906 -- 1 May 1911 23 October 1906 -- 1 May 1911 1,
</item 19>

<item 20>
List of Justices of the Supreme Court of Sri Lanka
May 1928 -- -- -- Fletcher Member of the Colombo Municipal Council 64 Philip James Macdonell 1873 - 1940 3 October 1930 - 1936 3 October 1930 - 1936 Chief
Justice of Trinidad and Tobago 65 Lucian Macull Dominic de Silva -- -- -- 66 William Edward Barber -- -- -- 67 Francis Harold Bertram 19 February 1935 -- -- --
68 Kenneth Poyser -- -- -- 69 Francis Soertsz - 1951 12 November 1936 -- -- -- 70 Sidney Abrahams England 1885 - 1957 3 July 1936 -- 1939 3 July 1936 -- 1939
University of Cambridge 71 Francis Moseley 2 August 1936 -- -- -- 72 Vincent Fernando 11 November 1937 -- -- -- 73 Hector Hearne 21 May 1937 -- -- -- 74 Arthur
Eric Keuneman 4 March 1938 -- -- -- University of Cambridge 75 Oswald Leslie De Kretser II Western 1882 - 1959 8 April 1938 --
</item 20>
=== END ITEM id=28545d19caea1794 ===
