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

=== ITEM id=353463948e281b72 ===
Gold sentences and facts:
Sentence 0: The story of Shakespeare 's Hamlet was derived from the legend of Amleth , preserved by 13th - century chronicler Saxo Grammaticus in his Gesta Danorum , as subsequently retold by the 16th - century scholar François de Belleforest . Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur - Hamlet , though some scholars believe he himself wrote the Ur - Hamlet , later revising it to create the version of Hamlet we now have . He almost certainly wrote his version of the title role for his fellow actor , Richard Burbage , the leading tragedian of Shakespeare 's time . In the 400 years since its inception , the role has been performed by numerous highly acclaimed actors in each successive century .
  Fact 0.0: The story of Shakespeare's Hamlet was derived from the legend of Amleth.
  Fact 0.1: The legend of Amleth was preserved by the 13th-century chronicler Saxo Grammaticus in his Gesta Danorum.
  Fact 0.2: The legend of Amleth was subsequently retold by the 16th-century scholar François de Belleforest.
  Fact 0.3: Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur-Hamlet.
  Fact 0.4: Some scholars believe Shakespeare himself wrote the Ur-Hamlet and later revised it to create the version of Hamlet we have today.
  Fact 0.5: Shakespeare almost certainly wrote his version of the title role for his fellow actor Richard Burbage.
  Fact 0.6: Richard Burbage was the leading tragedian of Shakespeare's time.
  Fact 0.7: In the 400 years since the role of Hamlet was created, it has been performed by numerous highly acclaimed actors.
  Fact 0.8: The role of Hamlet has been performed by highly acclaimed actors in each successive century for 400 years.

Retrieved items:
<item 1>
Hamlet
He is dethroned by the spectre of an actor , and we shall never be able to keep the usurper out of our dreams . Maurice Maeterlinck in La Jeune Belgique ( 1890
) . Shakespeare 's day to the Interregnum ( edit ) Shakespeare almost certainly wrote the role of Hamlet for Richard Burbage . He was the chief tragedian of the
Lord Chamberlain 's Men , with a capacious memory for lines and a wide emotional range . Judging by the number of reprints , Hamlet appears to have been
Shakespeare 's fourth most popular play during his lifetime -- only Henry IV Part 1 , Richard III and Pericles eclipsed it . Shakespeare provides no clear
indication of when his play is set ; however , as Elizabethan actors performed at the Globe in contemporary dress on minimal sets , this would not have affected
the staging . Firm evidence for specific early performances of the play is scant .
</item 1>

<item 2>
Hamlet
The Birth of Merlin Cardenio * Double Falsehood Edmund Ironside Fair Em Locrine The London Prodigal Love 's Labour 's Won The Merry Devil of Edmonton Mucedorus
The Puritan The Second Maiden 's Tragedy Sejanus His Fall Sir John Oldcastle Sir Thomas More * The Spanish Tragedy Thomas Lord Cromwell Thomas of Woodstock
Vortigern and Rowena A Yorkshire Tragedy Poems The Passionate Pilgrim To the Queen Life and works Birthplace and childhood home Bibliography Complete Works of
William Shakespeare Translations Early editions Editors English Renaissance theatre Globe Theatre Handwriting Lord Chamberlain 's Men / King 's Men The Theatre
Curtain Theatre New Place Portraits Religious views Sexuality Spelling of his name Stratford - upon - Avon Style Legacy Attribution studies Authorship question
Influence Memorials Screen adaptations Shakespeare Birthplace Trust Folger Shakespeare Library Shakespeare Quarterly Shakespeare 's Globe ( replica ) Bardolatry
Titles of works taken from Shakespeare Family Anne Hathaway ( wife ) Susanna Hall ( daughter ) Hamnet Shakespeare ( son ) Judith Quiney ( daughter ) Elizabeth
Barnard ( granddaughter ) John Shakespeare ( father ) Mary Arden ( mother ) Gilbert Shakespeare ( brother ) Joan Shakespeare ( sister ) Edmund
</item 2>

<item 3>
Hamlet
Firm evidence for specific early performances of the play is scant . What is known is that the crew of the ship Red Dragon , anchored off Sierra Leone ,
performed Hamlet in September 1607 ; that the play toured in Germany within five years of Shakespeare 's death ; and that it was performed before James I in
1619 and Charles I in 1637 . Oxford editor George Hibbard argues that , since the contemporary literature contains many allusions and references to Hamlet (
only Falstaff is mentioned more , from Shakespeare ) , the play was surely performed with a frequency that the historical record misses . All theatres were
closed down by the Puritan government during the Interregnum . Even during this time , however , playlets known as drolls were often performed illegally ,
including one called The Grave - Makers based on Act 5 , Scene 1 of Hamlet . Restoration and 18th century ( edit ) Title page and frontispiece for Hamlet ,
Prince of Denmark : A Tragedy . As it is now acted at the Theatres - Royal in Drury - Lane and Covent - Garden . London , 1776 The play was revived early in the
Restoration .
</item 3>

<item 4>
Hamlet
Jr. , in the American Company 's production in Philadelphia in 1759 . David Garrick 's iconic hand gesture expresses Hamlet 's shock at the first sight of the
ghost ( artist : unknown ) . John Philip Kemble made his Drury Lane debut as Hamlet in 1783 . His performance was said to be 20 minutes longer than anyone else
's , and his lengthy pauses provoked the suggestion by Richard Brinsley Sheridan that `` music should be played between the words '' . Sarah Siddons was the
first actress known to play Hamlet ; many women have since played him as a breeches role , to great acclaim . In 1748 , Alexander Sumarokov wrote a Russian
adaptation that focused on Prince Hamlet as the embodiment of an opposition to Claudius 's tyranny -- a treatment that would recur in Eastern European versions
into the 20th century . In the years following America 's independence , Thomas Apthorpe Cooper , the young nation 's leading tragedian , performed Hamlet among
other plays at the Chestnut Street Theatre in Philadelphia , and at the Park Theatre in New York .
</item 4>

<item 5>
Hamlet
It was immortalised both on record and on a film that played in US theatres for a week in 1964 as well as being the subject of books written by cast members
William Redfield and Richard L. Sterne . Other New York portrayals of Hamlet of note include that of Ralph Fiennes 's in 1995 ( for which he won the Tony Award
for Best Actor ) -- which ran , from first preview to closing night , a total of one hundred performances . About the Fiennes Hamlet Vincent Canby wrote in The
New York Times that it was `` ... not one for literary sleuths and Shakespeare scholars . It respects the play , but it does n't provide any new material for
arcane debates on what it all means . Instead it 's an intelligent , beautifully read ... '' Stacy Keach played the role with an all - star cast at Joseph Papp
's Delacorte Theatre in the early 70s , with Colleen Dewhurst 's Gertrude , James Earl Jones 's King , Barnard Hughes 's Polonius , Sam Waterston 's Laertes and
Raúl Juliá 's Osric .
</item 5>

<item 6>
Hamlet
Hamlet is not among them , suggesting that it had not yet been written . As Hamlet was very popular , Bernard Lott , the series editor of New Swan , believes it
`` unlikely that he ( Meres ) would have overlooked ... so significant a piece '' . The phrase `` little eyases '' in the First Folio ( F1 ) may allude to the
Children of the Chapel , whose popularity in London forced the Globe company into provincial touring . This became known as the War of the Theatres , and
supports a 1601 dating . Katherine Duncan - Jones accepts a 1600 -- 1 attribution for the date Hamlet was written , but notes that the Lord Chamberlain 's Men ,
playing Hamlet in the 3000 - capacity Globe , were unlikely to be put to any disadvantage by an audience of `` barely one hundred '' for the Children of the
Chapel 's equivalent play , Antonio 's Revenge ; she believes that Shakespeare , confident in the superiority of his own work , was making a playful and
charitable allusion to his friend John Marston 's very similar piece .
</item 6>

<item 7>
Hamlet
It was probably one of Shakespeare 's most popular works during his lifetime , and still ranks among his most performed , topping the performance list of the
Royal Shakespeare Company and its predecessors in Stratford - upon - Avon since 1879 . It has inspired many other writers -- from Johann Wolfgang von Goethe and
Charles Dickens to James Joyce and Iris Murdoch -- and has been described as `` the world 's most filmed story after Cinderella '' . The story of Shakespeare 's
Hamlet was derived from the legend of Amleth , preserved by 13th - century chronicler Saxo Grammaticus in his Gesta Danorum , as subsequently retold by the 16th
- century scholar François de Belleforest . Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur - Hamlet , though some scholars
believe he himself wrote the Ur - Hamlet , later revising it to create the version of Hamlet we now have . He almost certainly wrote his version of the title
role for his fellow actor , Richard Burbage , the leading tragedian of Shakespeare 's time .
</item 7>

<item 8>
Hamlet
ISBN 978 - 0 - 521 - 60580 - 9 . Hortmann , Wilhelm ( 2002 ) . `` Shakespeare on the Political Stage in the Twentieth Century '' . In Wells , Stanley ; Stanton
, Sarah . The Cambridge Companion to Shakespeare on Stage . Cambridge Companions to Literature . Cambridge : Cambridge University Press . pp. 212 -- 29 . ISBN 0
- 521 - 79711 - X . Howard , Jean E. ( 2003 ) . `` Feminist Criticism '' . In Wells , Stanley ; Orlin , Lena . Shakespeare : An Oxford Guide . Oxford Guides .
Oxford : Oxford University Press . ISBN 0 - 19 - 924522 - 3 . Innes , Christopher ( 1983 ) . Edward Gordon Craig . Directors in Perspective . Cambridge :
Cambridge University Press . ISBN 0 - 521 - 27383 - 8 . Itzkoff , Dave ( 30 June 2009 ) . `` Donmar Warehouse 's ' Hamlet ' Coming to Broadway With Jude Law ''
.
</item 8>

<item 9>
Hamlet
In the 400 years since its inception , the role has been performed by numerous highly acclaimed actors in each successive century . Three different early
versions of the play are extant : the First Quarto ( Q1 , 1603 ) ; the Second Quarto ( Q2 , 1604 ) ; and the First Folio ( F1 , 1623 ) . Each version includes
lines and entire scenes missing from the others . The play 's structure and depth of characterisation have inspired much critical scrutiny . One such example is
the centuries - old debate about Hamlet 's hesitation to kill his uncle , which some see as merely a plot device to prolong the action , but which others argue
is a dramatisation of the complex philosophical and ethical issues that surround cold - blooded murder , calculated revenge , and thwarted desire . More
recently , psychoanalytic critics have examined Hamlet 's unconscious desires , while feminist critics have re-evaluated and attempted to rehabilitate the often
maligned characters of Ophelia and Gertrude . Contents ( hide ) 1 Characters 2 Plot 2.1 Act I 2.2 Act II 2.3 Act III 2.
</item 9>

<item 10>
Hamlet
Jump up ^ MacCary suggests 1599 or 1600 ; James Shapiro offers late 1600 or early 1601 ; Wells and Taylor suggest that the play was written in 1600 and revised
later ; the New Cambridge editor settles on mid-1601 ; the New Swan Shakespeare Advanced Series editor agrees with 1601 ; Thompson and Taylor , tentatively ( ``
according to whether one is the more persuaded by Jenkins or by Honigmann '' ) suggest a terminus ad quem of either Spring 1601 or sometime in 1600 . Jump up ^
The whole conversation between Rozencrantz , Guildenstern and Hamlet concerning the touring players ' departure from the city is at Hamlet F1 2.2. 324 -- 360 .
Jump up ^ The Arden Shakespeare third series published Q2 , with appendices , in their first volume , and the F1 and Q1 texts in their second volume . The RSC
Shakespeare is the F1 text with additional Q2 passages in an appendix . The New Cambridge Shakespeare series has begun to publish separate volumes for the
separate quarto versions that exist of Shakespeare 's plays .
</item 10>

<item 11>
Hamlet
Hamlet - wikipedia Hamlet Jump to : navigation , search This article is about the play by William Shakespeare . For other uses , see Hamlet ( disambiguation ) .
The American actor Edwin Booth as Hamlet , ca . 1870 The Tragedy of Hamlet , Prince of Denmark , often shortened to Hamlet ( / ˈhæmlɪt / ) , is a tragedy
written by William Shakespeare at an uncertain date between 1599 and 1602 . Set in Denmark , the play dramatises the revenge Prince Hamlet is called to wreak
upon his uncle , Claudius , by the ghost of Hamlet 's father , King Hamlet . Claudius had murdered his own brother and seized the throne , also marrying his
deceased brother 's widow . Hamlet is Shakespeare 's longest play , and is considered among the most powerful and influential works of world literature , with a
story capable of `` seemingly endless retelling and adaptation by others '' .
</item 11>

<item 12>
Hamlet
For Ian Charleson : A Tribute . London : Constable and Company . ISBN 978 - 0094702509 . Moody , Jane ( 2002 ) . `` Romantic Shakespeare '' . In Wells , Stanley
; Stanton , Sarah . The Cambridge Companion to Shakespeare on Stage . Cambridge Companions to Literature . Cambridge : Cambridge University Press . pp. 37 -- 57
. ISBN 0 - 521 - 79711 - X . Morrison , Michael A. ( 2002 ) . `` Shakespeare in North America '' . In Wells , Stanley ; Stanton , Sarah . The Cambridge
Companion to Shakespeare on Stage . Cambridge Companions to Literature . Cambridge : Cambridge University Press . pp. 230 -- 58 . ISBN 0 - 521 - 79711 - X .
Morrison , Michael A. ( 1997 ) . John Barrymore , Shakespearean Actor . Cambridge : Cambridge University Press . ISBN 0 - 521 - 62028 - 7 . `` Hamlet 1963 '' .
Royal National Theatre . n.d.
</item 12>

<item 13>
Hamlet
1 Act I 2.2 Act II 2.3 Act III 2.4 Act IV 2.5 Act V 3 Sources 4 Date 5 Texts 6 Analysis and criticism 6.1 Critical history 6.2 Dramatic structure 6.3 Length 6.4
Language 7 Context and interpretation 7.1 Religious 7.2 Philosophical 7.3 Psychoanalytic 7.4 Feminist 8 Influence 9 Performance history 9.1 Shakespeare 's day
to the Interregnum 9.2 Restoration and 18th century 9.3 19th century 9.4 20th century 9.5 21st century 9.6 Film and TV performances 9.7 Stage pastiches 10 Notes
and references 10.1 Notes 10.2 References 11 Sources 11.1 Editions of Hamlet 11.2 Secondary sources 12 External links 12.1 Texts 12.2 Analysis 12.3 Related
works Characters ( edit ) Main article : Characters in Hamlet Hamlet -- Son of the late King and nephew of the present King , Claudius .
</item 13>

<item 14>
Hamlet
London , 1776 The play was revived early in the Restoration . When the existing stock of pre-civil war plays was divided between the two newly created patent
theatre companies , Hamlet was the only Shakespearean favourite that Sir William Davenant 's Duke 's Company secured . It became the first of Shakespeare 's
plays to be presented with movable flats painted with generic scenery behind the proscenium arch of Lincoln 's Inn Fields Theatre . This new stage convention
highlighted the frequency with which Shakespeare shifts dramatic location , encouraging the recurrent criticism of his failure to maintain unity of place . In
the title role , Davenant cast Thomas Betterton , who continued to play the Dane until he was 74 . David Garrick at Drury Lane produced a version that adapted
Shakespeare heavily ; he declared : `` I had sworn I would not leave the stage till I had rescued that noble play from all the rubbish of the fifth act . I have
brought it forth without the grave - digger 's trick , Osrick , & the fencing match '' . The first actor known to have played Hamlet in North America is Lewis
Hallam . Jr.
</item 14>

<item 15>
Hamlet
In stark contrast to earlier opulence , William Poel 's 1881 production of the Q1 text was an early attempt at reconstructing the Elizabethan theatre 's
austerity ; his only backdrop was a set of red curtains . Sarah Bernhardt played the prince in her popular 1899 London production . In contrast to the ``
effeminate '' view of the central character that usually accompanied a female casting , she described her character as `` manly and resolute , but nonetheless
thoughtful ... ( he ) thinks before he acts , a trait indicative of great strength and great spiritual power '' . In France , Charles Kemble initiated an
enthusiasm for Shakespeare ; and leading members of the Romantic movement such as Victor Hugo and Alexandre Dumas saw his 1827 Paris performance of Hamlet ,
particularly admiring the madness of Harriet Smithson 's Ophelia . In Germany , Hamlet had become so assimilated by the mid-19th century that Ferdinand
Freiligrath declared that `` Germany is Hamlet '' . From the 1850s , the Parsi theatre tradition in India transformed Hamlet into folk performances , with
dozens of songs added .
</item 15>

<item 16>
Hamlet
( father ) Mary Arden ( mother ) Gilbert Shakespeare ( brother ) Joan Shakespeare ( sister ) Edmund Shakespeare ( brother ) Richard Shakespeare ( grandfather )
John Hall ( son - in - law ) Thomas Quiney ( son - in - law ) Thomas Nash ( grandson - in - law ) * Shakespeare and other authors Lost William Shakespeare 's
Hamlet Characters Hamlet Claudius Gertrude Ghost Polonius Laertes Ophelia Horatio Rosencrantz and Guildenstern Fortinbras The Gravediggers Yorick Soliloquies ``
To be , or not to be '' `` Mortal coil '' `` What a piece of work is a man '' `` Speak the speech '' Words and phrases `` The lady doth protest too much ,
methinks '' `` Thy name is '' `` Primrose path '' Terminology Dumbshow Induction Quiddity Substitution Sources Criticism Legend of Hamlet The Spanish Tragedy Ur
- Hamlet Critical approaches Bibliographies Horwendill Saxo Grammaticus House of Gonzaga Damon and Pythias Influence Common phrases from Hamlet Hamlet in
popular culture References to Ophelia Language of flowers Human skull symbolism Performances Moscow Art Theatre ( 1911 -- 1912 )
</item 16>

<item 17>
Hamlet
Booth played Hamlet for 100 nights in the 1864 / 5 season at The Winter Garden Theatre , inaugurating the era of long - run Shakespeare in America . In the
United Kingdom , the actor - managers of the Victorian era ( including Kean , Samuel Phelps , Macready , and Henry Irving ) staged Shakespeare in a grand manner
, with elaborate scenery and costumes . The tendency of actor - managers to emphasise the importance of their own central character did not always meet with the
critics ' approval . George Bernard Shaw 's praise for Johnston Forbes - Robertson 's performance contains a sideswipe at Irving : `` The story of the play was
perfectly intelligible , and quite took the attention of the audience off the principal actor at moments . What is the Lyceum coming to ? '' In London , Edmund
Kean was the first Hamlet to abandon the regal finery usually associated with the role in favour of a plain costume , and he is said to have surprised his
audience by playing Hamlet as serious and introspective .
</item 17>

<item 18>
Hamlet
Sam Waterston later played the role himself at the Delacorte for the New York Shakespeare Festival , and the show transferred to the Vivian Beaumont Theatre in
1975 ( Stephen Lang played Bernardo and other roles ) . Stephen Lang 's Hamlet for the Roundabout Theatre Company in 1992 received mixed reviews and ran for
sixty - one performances . David Warner played the role with the Royal Shakespeare Theatre in 1965 . William Hurt ( at Circle Rep Off - Broadway , memorably
performing `` To Be Or Not to Be '' while lying on the floor ) , Jon Voight at Rutgers , and Christopher Walken ( fiercely ) at Stratford CT have all played the
role , as has Diane Venora at the Public Theatre . Off Broadway , the Riverside Shakespeare Company mounted an uncut first folio Hamlet in 1978 at Columbia
University , with a playing time of under three hours . In fact , Hamlet is the most produced Shakespeare play in New York theatre history , with sixty - four
recorded productions on Broadway , and an untold number Off Broadway .
</item 18>

<item 19>
Hamlet
Jenkins suggests that any personal satire may be found in the name `` Polonius '' , which might point to a Polish or Polonian connection . G.R. Hibbard
hypothesised that differences in names ( Corambis / Polonius : Montano / Raynoldo ) between the First Quarto and other editions might reflect a desire not to
offend scholars at Oxford University . Date ( edit ) John Barrymore as Hamlet ( 1922 ) `` Any dating of Hamlet must be tentative '' , cautions the New Cambridge
editor , Phillip Edwards . The earliest date estimate relies on Hamlet 's frequent allusions to Shakespeare 's Julius Caesar , itself dated to mid-1599 . The
latest date estimate is based on an entry , of 26 July 1602 , in the Register of the Stationers ' Company , indicating that Hamlet was `` latelie Acted by the
Lo : Chamberleyne his servantes '' . In 1598 , Francis Meres published his Palladis Tamia , a survey of English literature from Chaucer to its present day ,
within which twelve of Shakespeare 's plays are named .
</item 19>

<item 20>
Hamlet
Laurence Olivier 's 1948 moody black - and - white Hamlet won Best Picture and Best Actor Oscars , and is still , as of 2017 , the only Shakespeare film to have
done so . His interpretation stressed the Oedipal overtones of the play , and cast 28 - year - old Eileen Herlie as Hamlet 's mother , opposite himself , at 41
, as Hamlet . In 1953 , actor Jack Manning performed the play in 15 - minute segments over two weeks in the short - lived late night DuMont series Monodrama
Theater . New York Times TV critic Jack Gould praised Manning 's performance as Hamlet . Renowned Shakespearean actor - directors Sir John Gielgud , Sir
Laurence Olivier and Sir Kenneth Branagh consider the definitive rendition of the play to be the 1964 Soviet film Gamlet ( Russian : Гамлет ) based on a
translation by Boris Pasternak and directed by Grigori Kozintsev , with a score by Dmitri Shostakovich . Innokenty Smoktunovsky was cast in the role of Hamlet .
</item 20>
=== END ITEM id=353463948e281b72 ===

=== ITEM id=2deeb1cdd83cd622 ===
Gold sentences and facts:
Sentence 0: Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece . It first aired on ITV in the United Kingdom on 26 September 2010 , and on PBS in the United States on 9 January 2011 , as part of the Masterpiece Classic anthology . Six series have been made , the sixth airing in the autumn of 2015 in the UK and Ireland , and in January 2016 in the United States . On 26 March 2015 , the sixth series was confirmed to be the final series , with the final episode airing in the UK on 25 December 2015 on ITV . During the course of the programme , 52 episodes of Downton Abbey aired over six series .
  Fact 0.0: Downton Abbey is a British period drama television series.
  Fact 0.1: Downton Abbey was created by Julian Fellowes.
  Fact 0.2: Downton Abbey was co-produced by Carnival Films and Masterpiece.
  Fact 0.3: Downton Abbey first aired on ITV in the United Kingdom on 26 September 2010.
  Fact 0.4: Downton Abbey first aired on PBS in the United States on 9 January 2011.
  Fact 0.5: The PBS airing was part of the Masterpiece Classic anthology.
  Fact 0.6: Six series of Downton Abbey have been made.
  Fact 0.7: The sixth series aired in the autumn of 2015 in the UK and Ireland.
  Fact 0.8: The sixth series aired in January 2016 in the United States.
  Fact 0.9: On 26 March 2015, the sixth series was confirmed to be the final series.
  Fact 0.10: The final episode of Downton Abbey aired in the UK on 25 December 2015 on ITV.
  Fact 0.11: 52 episodes of Downton Abbey aired over six series.

Retrieved items:
<item 1>
List of Downton Abbey episodes
The Dowager Countess gets a feisty new lady 's maid , Denker , who falls out with pompous butler , Spratt ; Isobel enjoys the resulting spats . Cora and Robert
reconcile . At a point - to - point , Mary ( who got a daringly modern bob cut earlier in York ) encounters Gillingham and his ex-fiancée , Mabel Lane Fox , and
Charles Blake , whose plan to reunite Gillingham and Mabel seems to be working . After visiting Mrs Patmore 's cottage , Carson rather nervously asks Mrs Hughes
if she would be interested in investing in a property with him . Robert 's dog , Isis , appears to be unwell . 41 7 `` Episode Seven '' Philip John Julian
Fellowes 2 November 2014 ( 2014 - 11 - 02 ) 10.77 1924 : Rose introduces her new friend Atticus Aldridge and his parents , Lord and Lady Sinderby , to the
family .
</item 1>

<item 2>
List of Downton Abbey episodes
List of Downton Abbey episodes - Wikipedia List of Downton Abbey episodes Jump to : navigation , search This article 's plot summaries may be too long or
excessively detailed . Please help improve them by removing unnecessary details and making them more concise . ( January 2016 ) ( Learn how and when to remove
this template message ) Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece .
It first aired on ITV in the United Kingdom on 26 September 2010 , and on PBS in the United States on 9 January 2011 , as part of the Masterpiece Classic
anthology . Six series have been made , the sixth airing in the autumn of 2015 in the UK and Ireland , and in January 2016 in the United States . On 26 March
2015 , the sixth series was confirmed to be the final series , with the final episode airing in the UK on 25 December 2015 on ITV . During the course of the
programme , 52 episodes of Downton Abbey aired over six series .
</item 2>

<item 3>
List of Downton Abbey episodes
overall No. in series Title Directed by Written by Original air date UK viewers ( millions ) 26 `` Episode One '' David Evans Julian Fellowes 22 September 2013
( 2013 - 09 - 22 ) 11.96 February 1922 . Six months on , a distraught Lady Mary mourns Matthew , and feels little motherly love for baby George , now six months
old . Lord Grantham and Branson dispute the management of the estate and struggle to pay death duties . Miss O'Brien suddenly leaves to serve Lady Flintshire ,
on her way to India . Needing a maid in a hurry , Cora hires former maid Edna , who has trained as a lady 's maid , on the strength of the reference which Tom
persuaded Mrs Hughes to give her ; Carson and Mrs Hughes see trouble ahead , and warn Tom to keep his distance . Miss West , the nanny of George and Sybbie ,
Mary 's son and Tom 's daughter , respectively , acts insolently with Thomas , and the underbutler lets Cora know of her tendency to leave them to their own
devices .
</item 3>

<item 4>
List of Downton Abbey episodes
45 Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 16 `` Christmas at Downton Abbey '' Brian Percival
Julian Fellowes 25 December 2011 ( 2011 - 12 - 25 ) 12.11 Series 3 ( 2012 ) ( edit ) ITV confirmed the commissioning of a third series on 3 November 2011 . It
entered production in early 2012 , and began airing 16 September 2012 on ITV and aired in the United States beginning 6 January 2013 . Series 3 No . overall No.
in series Title Directed by Written by Original air date UK viewers ( millions ) 17 `` Episode One '' Brian Percival Julian Fellowes 16 September 2012 ( 2012 -
09 - 16 ) 11.43 7.9 ( PBS ) March / April 1920 . Cora 's mother , Martha Levinson , sweeps into Downton for Matthew and Mary 's wedding , aggravating the
Dowager Countess ( among others ) with her critical and `` revolutionary '' American way of seeing things .
</item 4>

<item 5>
List of Downton Abbey episodes
Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 52 `` The Finale '' Michael Engler Julian Fellowes 25
December 2015 ( 2015 - 12 - 25 ) 11.22 29 September -- 31 December 1925 : Carson fumbles serving dinner when his hands begin shaking , suffering from an
unspecified hereditary disease his family called ' the palsy ' . Thomas secures a job with an elderly couple with a staff of only three , but is unhappy there .
Edith offers to expand Spratt 's magazine column to a whole page ; Denker discovers Spratt 's secret , and tries to get him dismissed by revealing it to the
Dowager Countess , but she finds the column jolly amusing and keeps him on . Molesley leaves service when the Headmaster offers him a teaching position , plus a
cottage ; upon parting , he and Baxter finally express their mutual romantic affection . Lord Merton tells Isobel he suffers from pernicious anaemia , but still
wants to marry her .
</item 5>

<item 6>
List of Downton Abbey episodes
Bates and Anna plan their future , and contemplate selling Bates 's mother 's house in London and buying a house or hotel nearby to let out . Daisy feels let
down by the Labour government , and is no longer keen to continue studying , but Molesley and Mr Mason persuade her otherwise . Tom has written to his cousin in
Boston about moving to the United States . Lord Merton 's two sons are rude and insolent to Isobel during dinner ; Larry , who had at an earlier dinner insulted
Tom and drugged his drink , sneers that Isobel is a middle - class woman who can not possibly succeed in her public role as his father 's wife . His angry
father orders him to leave . Atticus proposes to Rose . Robert 's beloved dog Isis is ill with cancer . He and Cora take her into their bed to comfort her in
her final hours .
</item 6>

<item 7>
List of Downton Abbey episodes
After the party , Mary sees Rose and Jack kissing in the servants ' hall . Government inspectors arrive to inspect the estate : Mr Napier , an old friend of
Lady Mary , and Mr Blake , an acerbic liberal who politely clashes with her . 32 7 `` Episode Seven '' Ed Hall Julian Fellowes 3 November 2013 ( 2013 - 11 - 03
) 11.93 July 1922 . Robert leaves for America to bail Cora 's playboy brother out of trouble . Mary , told by Mrs Hughes about what happened to Anna , persuades
Robert to take Thomas with him as his valet instead of Bates , leaving Bates to support Anna . The Dowager Countess falls ill with bronchitis , and is nursed by
a selfless Isobel , who cheerfully ignores her patient 's snippy comments . Tom attends a council meeting to pursue his passion for politics , and meets a
chirpy young woman . Mary and Mr Blake inspect the newly arrived pigs ; finding them dehydrated and near death , they haul buckets of water together , getting
muddy and exhausted , though rather enjoying it .
</item 7>

<item 8>
List of Downton Abbey episodes
Molesley and Baxter take a photo of Bates to different pubs in York , and find the one where he had lunch on the day in question , proving he was not in London
when Green was killed . The witness who identified Anna becomes uncertain , and she is released on bail . A big Christmas party is held for the Downton
household . It also serves as a goodbye party for Tom , who has found work as a writer in America and will be taking his daughter Sybbie with him . Bates
returns and enjoys a tender reunion with Anna . During a private break , Violet confesses to Isobel that she and Prince Kuragan had attempted to run away
together . Series 6 ( 2015 ) ( edit ) The sixth series premiered on 20 September 2015 in the UK and on 3 January 2016 in the United States . This series was the
last , the 2015 Christmas special titled `` The Finale '' . Due to increasingly popular ratings worldwide , a film is said to be in production . Series 6 No .
overall No.
</item 8>

<item 9>
List of Downton Abbey episodes
28 `` Episode Three '' Catherine Morshead Julian Fellowes 6 October 2013 ( 2013 - 10 - 06 ) 11.86 April 1922 . A house party is held , including a performance
by Dame Nellie Melba ( Kiri Te Kanawa ) . Carson feels it is inappropriate for an ' Australian singer ' -- however eminent -- to dine with the family , and
proposes to serve her dinner in her bedroom ; Cora is outraged , and insists Dame Nellie join them . Lady Mary renews an acquaintance with the suave Lord
Gillingham , who flirts with her . Lord Gillingham 's valet Mr Green is overly - familiar with Anna , and during Dame Nellie 's performance he violently
assaults and rapes her in the servants ' hall . Another guest , Lord Sampson , wins heavily at poker ; Mr Gregson , Edith 's publisher friend , believes him to
be a card sharp , and uses his own poker skills to win back everyone 's money . Tom feels uncomfortable amongst all the toffs ; Edna takes advantage by getting
him drunk and sneaking into his bedroom afterwards .
</item 9>

<item 10>
List of Downton Abbey episodes
With the future of Downton hanging in the balance , Mary and the Dowager Countess conspire to show Downton at its grandest to persuade Mrs Levinson to give
Downton more money and save them from financial ruin . Their attempts are impeded by the oven breaking down , giving Mrs Levinson a chance to take over running
the party herself in radical fashion . She reveals , when finally asked for help , that though she will `` entertain them in New York '' she can not provide
them with money , as her own late husband tied it up in the estate , much as Violet 's did . She tells them they have to adapt to the changing world , and
states her intent to return to America . Meanwhile downstairs , O'Brien and Thomas wage war against one another due to Alfred 's recent promotion to valet to
Matthew , whilst Mrs Levinson 's maid takes a shine to Alfred . Mrs Hughes faces a cancer scare that she shares only with Mrs Patmore and Doctor Clarkson , and
Isobel Crawley finds that Ethel has become a prostitute .
</item 10>

<item 11>
List of Downton Abbey episodes
45 `` Episode Two '' Minkie Spiro Julian Fellowes 27 September 2015 ( 2015 - 09 - 27 ) 10.04 April 1925 . The conflict between Violet and Isobel over the
hospital continues to escalate , with Cora siding with Isobel . Mary chides Robert for offering Carson the servants ' hall for his and Mrs Hughes 's wedding
reception , and offers the upstairs instead ; Mrs Hughes insists on a separate venue which better represents who they are , which leads to friction between the
couple . Thomas interviews for another job , believing everyone wants him gone . Edith argues vehemently with Mr Skinner , the magazine 's publisher , whom she
believes dislikes all her ideas because she is a woman . Mary takes Anna to a Harley Street doctor , who proposes minor surgery during her next pregnancy to
prevent another miscarriage . Mary arranges for the estate 's pigs to be entered in the local livestock show competition , but she unwisely takes Marigold with
her and little George when she goes to inspect the animals at the farm .
</item 11>

<item 12>
List of Downton Abbey episodes
Edith and Bertie are married on New Year 's Eve and leave to return to Brancaster Castle , where young Marigold is waiting with her step - grandmother . Dr
Clarkson informs Lord Merton that he has only a mild form of anaemia . During the reception , Anna suddenly goes into labour and gives birth to a healthy son .
Carson realizes his illness will ultimately prevent him from performing his duties , and tenders his resignation ; Robert reluctantly accepts , and suggests
that Thomas return as Butler ; Carson can retire with a pension , retaining an oversight role , which pleases all three . Violet accepts that Cora has taken
over her prime position within the family , and they reconcile . Notes ( edit ) Jump up ^ 10.245 million on ITV1 , 919,000 on ITV1 HD , and 601,000 on ITV1 + 1
. Jump up ^ 9.824 million on ITV1 , 978,000 on ITV1 HD , and 531,000 on ITV1 + 1 .
</item 12>

<item 13>
List of Downton Abbey episodes
27 `` Episode Two '' David Evans Julian Fellowes 29 September 2013 ( 2013 - 09 - 29 ) 12.10 March 1922 . A letter is found from Matthew , appointing Mary his
sole heir ; Lord Grantham is displeased by this , and prefers Mary be uninvolved in managing the estate -- he wants sole charge . Violet secretly supports Mary
, and urges her to learn the business from Tom . Discovering that Molesley has fallen on hard times , is working as a labourer , and has debts , Bates gets
money from the Dowager Countess , and pretends he is paying back Molesley for an earlier loan . Lady Rose and Anna attend a tea dance in York that is for the
servant class ; Rose dances with an under - gardener , but when another man tries to cut in , a fight ensues ; Rose and Anna quickly exit . Lord Grantham
announces that his solicitor has confirmed that Matthew 's letter is as good as a Will , and everyone urges him to include Mary in running the estate .
</item 13>

<item 14>
List of Downton Abbey episodes
He and Cora take her into their bed to comfort her in her final hours . 42 8 `` Episode Eight '' Michael Engler Julian Fellowes 9 November 2014 ( 2014 - 11 - 09
) 10.44 1924 : Everyone is in London for Rose and Atticus 's wedding , but the atmosphere is awkward ; Rose 's mother , Lady Flintshire , disapproves because
Atticus is Jewish , while Atticus 's father does not approve of his son marrying outside the faith . Lady Flintshire is especially antagonistic and unpleasant
to everyone , including her husband , whom she is divorcing . She attempts to sabotage the wedding with staged photographs of Atticus with a prostitute , whose
advances he actually refused . On the wedding day , Lady Flintshire informs Atticus 's father of her divorce , but Atticus 's mother intervenes , warning her
husband to stay silent . Inspector Vyner calls Anna to take part in an identity parade at Scotland Yard , and it is at first unclear whether she has been picked
out by a witness .
</item 14>

<item 15>
List of Downton Abbey episodes
68 8 ( + 1 ) 16 September 2012 ( 2012 - 09 - 16 ) 4 November 2012 ( 2012 - 11 - 04 ) 25 December 2012 ( special ) 11.91 8 ( + 1 ) 22 September 2013 ( 2013 - 09
- 22 ) 10 November 2013 ( 2013 - 11 - 10 ) 25 December 2013 ( special ) 11.84 5 8 ( + 1 ) 21 September 2014 ( 2014 - 09 - 21 ) 9 November 2014 ( 2014 - 11 - 09
) 25 December 2014 ( special ) 10.40 6 8 ( + 1 ) 20 September 2015 ( 2015 - 09 - 20 ) 8 November 2015 ( 2015 - 11 - 08 ) 25 December 2015 ( special ) 10.
</item 15>

<item 16>
List of Downton Abbey episodes
Michael Gregson is about to depart for Germany ; if he becomes a German citizen , he may be able to divorce his insane wife . Lady Rosamund discovers that Edith
spent the night with Gregson , and warns her about damaging her reputation . Lord Gillingham follows Mary back from London and proposes marriage . She refuses ,
saying she is still grieving Matthew 's death . 30 5 `` Episode Five '' Philip John Julian Fellowes 20 October 2013 ( 2013 - 10 - 20 ) 11.39 May 1922 . Alfred
applies to a chef training program at The Ritz , under Escoffier , but is turned down . Carson considers re-hiring Mr Molesley if Alfred leaves , but Molesley ,
unhappy at being demoted to a footman , dithers too long over the offer , and loses the opportunity . Thomas pressures Cora 's new lady 's maid , Baxter , to
spy on everyone for him . When a tenant farmer dies owing significant back rent , Mary and Tom want to end the lease and run the farm themselves .
</item 16>

<item 17>
List of Downton Abbey episodes
33 11 `` Episode Four '' Brian Kelly Julian Fellowes 9 October 2011 ( 2011 - 10 - 09 ) 11.30 12 5 `` Episode Five '' Brian Kelly Julian Fellowes 16 October 2011
( 2011 - 10 - 16 ) 11.59 13 6 `` Episode Six '' Andy Goddard Julian Fellowes 23 October 2011 ( 2011 - 10 - 23 ) 11.33 14 7 `` Episode Seven '' James Strong
Julian Fellowes 30 October 2011 ( 2011 - 10 - 30 ) 12.26 15 8 `` Episode Eight '' James Strong Julian Fellowes 6 November 2011 ( 2011 - 11 - 06 ) 12.45
Christmas special No .
</item 17>

<item 18>
List of Downton Abbey episodes
Mary confronts Blake about this ; he replies that he wanted to win her by himself -- it will be a fair fight with Gillingham . Edith has given birth to a girl .
Rosamund arranged the child 's adoption in Switzerland , but against Rosamund 's protestations , Edith reverts to her original plan and arranges the baby girl
's placement with a tenant farmer , Mr Drewe of Yew Tree Farm , keeping her parentage secret , due to the girl 's illegitimacy . It is reported that Gregson was
last seen confronting political thugs in brown shirts . Harold is impressed by the food served and requests his valet Ethan find an English cook for his
American household . Attracted to Daisy , Ethan offers her the job , but she declines ; Ivy volunteers instead . The Countess offers the servants a fun day out
; Carson is persuaded by Mrs Hughes to choose a day at the seaside . Thomas makes a last effort to squeeze Miss Baxter for scandal but , encouraged by Molesley
's support , she defies him . Mrs Hughes entices Carson to go wading in the surf , holding her hand for support .
</item 18>

<item 19>
List of Downton Abbey episodes
Series 6 No . overall No. in series Title Directed by Written by Original air date UK viewers ( millions ) 44 `` Episode One '' Minkie Spiro Julian Fellowes 20
September 2015 ( 2015 - 09 - 20 ) 10.32 April 1925 . Big changes are afoot . Robert anticipates having to cut costs and reduce staff , worrying Carson . Mrs
Hughes , nervous she will be embarrassed when performing her wifely duties after marrying Carson , asks Mrs Patmore to sound him out ; after much embarrassment
, Carson says he expects them to have a full marriage , which reassures Mrs Hughes . The local hospital is threatened with a take - over by the larger County
Hospital ; the board is split , with Violet objecting , and Isobel approving in the name of efficiency . Rita Bevan , a former chambermaid at the hotel where
Mary and Lord Gillingham stayed , attempts to blackmail Mary by exposing their tryst .
</item 19>

<item 20>
List of Downton Abbey episodes
Anna is pregnant , so Mary plans to take her to the doctor in three months ' time . Thomas is interviewed by an eccentric widower , Sir Michael Reresby ( Ronald
Pickup ) for a position in decrepit Dryden Park , but he declines the offer . Violet 's butler , Spratt , is behaving strangely , which Denker notices . When
Sergeant Willis reveals that Spratt 's nephew has escaped from prison , Denker is certain that Spratt has helped him , and can now hold that over him . Daisy
hopes that Mr Mason can take over the Drewes ' farm . She mistakenly believes that Cora has already arranged it . Mr Carson and Mrs Hughes are married in the
church . During the wedding breakfast at the village school , Tom Branson and his daughter , Sybbie , unexpectedly arrive from Boston ; he announces he feels
Downton is his home and wants to stay . 47 `` Episode Four '' Philip John Julian Fellowes 11 October 2015 ( 2015 - 10 - 11 ) 10.39 May 1925 .
</item 20>
=== END ITEM id=2deeb1cdd83cd622 ===

=== ITEM id=102da957f152d190 ===
Gold sentences and facts:
Sentence 0: The Eagles headed into their bye week with the best record in the NFL ( 8 -- 1 ) , and with Wentz leading the NFL MVP discussion with an NFL - leading 23 touchdowns to 5 interceptions . During their bye , the Eagles signed former Giants offensive tackle Will Beatty and former Saints linebacker Dannell Ellerbe to not only add depth but also players with Super Bowl experiences . Coming off of the bye week , the Philadelphia Eagles entered a Sunday night showdown with the defending NFC East champion Dallas Cowboys . The Eagles came out sluggish and trailed 9 -- 7 at the half . The team exploded in the second half though , rattling off 30 unanswered points to soundly defeat their rival by a final score of 37 -- 9 . The Eagles were rolling on a nine - game winning streak after a huge blowout win over the Chicago Bears . The Eagles traveled to Seattle in Week 13 in a huge Sunday Night showdown against Russell Wilson and the Seattle Seahawks . The Eagles struggled throughout the whole game , blowing many scoring opportunities and allowing Wilson to throw 3 touchdowns . The Eagles lost 24 -- 10 , ending their win streak . However , the Eagles bounced back in Week 14 win over the Los Angeles Rams in a tough 43 -- 35 win . However , Carson Wentz left the game in the third quarter with a knee injury . It was later found out that Wentz tore his ACL , ending his MVP caliber season . Backup Nick Foles would once again take over as starting quarterback . In Foles 's first start against the New York Giants , he would lead them back from a 20 -- 7 deficit and score 4 touchdowns and win the game 34 -- 29 . Foles struggled in the last two games of the season against the Oakland Raiders and the Dallas Cowboys , and threw a touchdown and 2 interceptions in that span . Despite this , the Eagles finished 13 -- 3 and secured the top seed in the NFC . The Eagles opened as the underdogs , the first time in history that a No. 1 seed has opened up the postseason as an underdog . Despite this , Foles would lead the Eagles past the Atlanta Falcons in the Divisional Round 15 -- 10 . In the next game Foles and the Eagles annihilated the Minnesota Vikings 38 -- 7 in the NFC Championship nicknamed the Minneapolis Massacre , mocking the Minneapolis Miracle from their previous playoff victory . Foles had his best game since week 15 and threw for 352 passing yards and 3 touchdowns including an impressive flea flicker touchdown pass . This win marked the franchise 's third Super Bowl appearance and a berth in Super Bowl LII for a 2005 rematch against Tom Brady and the New England Patriots .
  Fact 0.0: The Eagles headed into their bye week with the best record in the NFL, at 8-1.
  Fact 0.1: Carson Wentz was leading the NFL MVP discussion.
  Fact 0.2: Wentz had an NFL-leading 23 touchdowns.
  Fact 0.3: Wentz had 5 interceptions.
  Fact 0.4: During their bye, the Eagles signed former Giants offensive tackle Will Beatty.
  Fact 0.5: During their bye, the Eagles signed former Saints linebacker Dannell Ellerbe.
  Fact 0.6: The signings added depth to the Eagles.
  Fact 0.7: Beatty and Ellerbe have Super Bowl experience.
  Fact 0.8: Coming off the bye week, the Eagles entered a Sunday night showdown with the defending NFC East champion Dallas Cowboys.
  Fact 0.9: The Eagles came out sluggish against the Cowboys and trailed 9-7 at the half.
  Fact 0.10: In the second half, the Eagles scored 30 unanswered points.
  Fact 0.11: The Eagles defeated the Cowboys 37-9.
  Fact 0.12: The Eagles were on a nine-game winning streak.
  Fact 0.13: The nine-game winning streak came after a huge blowout win over the Chicago Bears.
  Fact 0.14: The Eagles traveled to Seattle in Week 13 for a Sunday Night showdown against Russell Wilson and the Seattle Seahawks.
  Fact 0.15: The Eagles struggled throughout that game, blowing many scoring opportunities.
  Fact 0.16: Wilson threw 3 touchdowns in that game.
  Fact 0.17: The Eagles lost to Seattle 24-10.
  Fact 0.18: The loss ended the Eagles' win streak.
  Fact 0.19: The Eagles bounced back in Week 14 with a tough 43-35 win over the Los Angeles Rams.
  Fact 0.20: Carson Wentz left the game in the third quarter with a knee injury.
  Fact 0.21: It was later found that Wentz tore his ACL.
  Fact 0.22: The ACL tear ended Wentz's MVP-caliber season.
  Fact 0.23: Backup Nick Foles would once again take over as starting quarterback.
  Fact 0.24: In Foles's first start against the New York Giants, he led the Eagles back from a 20-7 deficit.
  Fact 0.25: In that game, Foles scored 4 touchdowns.
  Fact 0.26: The Eagles won that game 34-29.
  Fact 0.27: Foles struggled in the last two games of the season against the Oakland Raiders and the Dallas Cowboys.
  Fact 0.28: Across those two games, Foles threw a touchdown and 2 interceptions.
  Fact 0.29: Despite this, the Eagles finished 13-3.
  Fact 0.30: The Eagles secured the top seed in the NFC.
  Fact 0.31: The Eagles opened the postseason as underdogs.
  Fact 0.32: It was the first time in history that a No. 1 seed opened the postseason as an underdog.
  Fact 0.33: Foles led the Eagles past the Atlanta Falcons 15-10 in the Divisional Round.
  Fact 0.34: In the next game, Foles and the Eagles annihilated the Minnesota Vikings 38-7 in the NFC Championship.
  Fact 0.35: That NFC Championship game was nicknamed the Minneapolis Massacre.
  Fact 0.36: The nickname mocked the Minneapolis Miracle from the Eagles' previous playoff victory.
  Fact 0.37: Foles had his best game since week 15 in the NFC Championship.
  Fact 0.38: Foles threw for 352 passing yards in that game.
  Fact 0.39: Foles threw 3 touchdowns in that game, including an impressive flea flicker touchdown pass.
  Fact 0.40: The win marked the franchise's third Super Bowl appearance.
  Fact 0.41: The win gave the Eagles a berth in Super Bowl LII.
  Fact 0.42: Super Bowl LII was a rematch of 2005 against Tom Brady and the New England Patriots.
Sentence 1: Playoff record ( all - time ) : 22 -- 21 ( last appearance after beating New England Patriots in Super Bowl LII )
  Fact 1.0: The Eagles' all-time playoff record is 22-21.
  Fact 1.1: The record is as of their last appearance, after beating the New England Patriots in Super Bowl LII.

Retrieved items:
<item 1>
The New England Patriots have competed in the NFL since 1970, following their AFL years (1960–69), and play in the AFC East. Listed achievements include 20
division titles, 10 conference championships, and five Super Bowl wins: XXXVI, XXXVIII, XXXIX, XLIX, and LI. Key rivalries include the Bills, Dolphins, Jets,
Ravens, Broncos, Colts, and the Brady–Manning rivalry. Retired numbers include 20, 40
</item 1>

<item 2>
Super Bowl XXXIX
The Eagles failed to recover their ensuing onside kick attempt , with Christian Fauria catching the ball cleanly and sliding down to seal possession for New
England . The Patriots then played it safe by running the ball 3 times and forcing Philadelphia to use all of its timeouts . New England punter Josh Miller then
pinned the Eagles back at their own 4 - yard line with just 46 seconds left in the game . Philadelphia then tried one last desperate drive to win or tie the
game . But on first down , McNabb was pressured into making a rushed pass to Westbrook at the line of scrimmage . Instead of dropping the pass to stop the clock
, Westbrook made the mistake of catching the ball and was immediately tackled for no gain , keeping the clock running and forcing the Eagles to run back to the
line of scrimmage for their next play with no huddle . On second down , McNabb threw an incomplete pass intended for Owens . Finally on third down , McNabb
threw a pass that deflected off of the outstretched fingertips of Smith and into the arms of Harrison for an interception with nine seconds left .
</item 2>

<item 3>
Philadelphia Eagles
Season records Main article : List of Philadelphia Eagles seasons Regular season record ( all - time ) : 568 -- 594 -- 26 Playoff record ( all - time ) : 22 --
21 ( last appearance after beating New England Patriots in Super Bowl LII ) Most points in a season : 474 points ( 2014 ) NFL championships won : 4 ( 3 before
the 1967 NFL - AFL merger created the Super Bowl ) Super Bowls won : 1 out of 3 appearances Passing leader ( all - time ) : Donovan McNabb -- 32,873 yards
Rushing leader ( all - time ) : LeSean McCoy -- 6,792 yards Receiving leader ( all - time ) : Harold Carmichael -- 8,978 yards Winningest coach ( all - time ) :
Andy Reid -- 130 wins Top player by approximate value ( all - time ) : Donovan McNabb -- 126 AV Rivalries New York Giants Main article : Eagles -- Giants
rivalry One of the NFL 's oldest , this rivalry began on October 15 , 1933 when the Giants defeated the newly founded Eagles 56 -- 0 .
</item 3>

<item 4>
The New England Patriots, founded in 1960 as the Boston Patriots and based in Foxborough, Massachusetts, are featured alongside Super Bowl XXXIX head coach Bill
Belichick and his coaching staff. The material covers franchise history, players, coaches, stadiums, culture, and notable events including the Snowplow Game,
Tuck Rule Game, 16–0 season, Spygate, Helmet Catch, Deflategate, 28–3 comeback, and Philly Special, plus rivalries with Buffalo
</item 4>

<item 5>
Super Bowl XXXIX
Tom Brady took a knee to run out the clock , clinching the 3rd Super Bowl title in 4 years for the Patriots , and in the eyes of many establishing themselves as
a dynasty . Adam Vinatieri warms up before the game An Eagles offensive play Philadelphia kicks off after scoring a touchdown Brian Westbrook 's touchdown catch
( photo 1 of 2 ) Brian Westbrook 's touchdown catch ( photo 2 of 2 ) Box score ( edit ) Super Bowl XXXIX : New England Patriots 24 , Philadelphia Eagles 21
Total Patriots ( AFC ) 0 7 7 10 24 Eagles ( NFC ) 0 7 7 7 21 at Alltel Stadium , Jacksonville , Florida Date : February 6 , 2005 Game time : 6 : 38 p.m. EST
Game weather : 59 ° F ( 15 ° C ) , clear ( hide ) Scoring summary Quarter Time Drive Team Scoring information Score Plays Yards TOP NE PHI 9 : 55 9 81 4 : 36
PHI L.J.
</item 5>

<item 6>
Super Bowl XXXIX was played February 6, 2005, at Alltel Stadium in Jacksonville, Florida. The New England Patriots defeated the Philadelphia Eagles 24–21,
winning their third championship in four seasons. Patriots wide receiver Deion Branch was named MVP. Attendance was 78,125, and Terry McAulay was the referee.
The Patriots were favored by seven points.
</item 6>

<item 7>
On February 6, 2005, the New England Patriots defeated the Philadelphia Eagles 24–21 at Jacksonville’s Alltel Stadium, earning their third Super Bowl title in
four seasons. After a 14–14 tie entering the fourth quarter, Corey Dillon scored and Adam Vinatieri added a field goal. Donovan McNabb’s late touchdown to Greg
Lewis brought Philadelphia within three, but the Patriots held on. McNabb threw three interceptions; Tom Brady passed for 236 yards and two touchdowns.
</item 7>

<item 8>
In Super Bowl XXXIX, New England led Philadelphia 24–14 late after Adam Vinatieri’s 22-yard field goal. Donovan McNabb’s next drive ended in an interception by
Tedy Bruschi. The Eagles later drove 79 yards in 13 plays, but Tom Brady ran out the clock. The Patriots won 24–21 on February 6, 2005, securing their third
Super Bowl title in four years.
</item 8>

<item 9>
Super Bowl XXXIX
For the Eagles , with the loss , the city of Philadelphia would not see its first championship since the 76ers swept the 1983 NBA Finals until the next time
their city 's teams played for a championship , when the Phillies won the 2008 World Series . The Eagles did not return to the Super Bowl until 2017 , also with
a 13 - 3 record , and defeating the Falcons and Vikings in the playoffs . The Eagles and the Patriots met again in Super Bowl LII , following the 2017 season ,
with the Eagles taking their revenge 41 -- 33 . This is the last time that a team has won back - to - back Super Bowls , with the Patriots losing their second
playoff game a year later and then , for the next eight years , every team either losing their first playoff game or missing them altogether . The streak was
broken in 2014 when the Seahawks defeated the Panthers and ultimately advanced to the Super Bowl , only to lose to a Patriots goal line stand .
</item 9>

<item 10>
The Patriots won the rematch 23–7. Fog forced the broadcast to rely heavily on Skycam. For the eighth straight year, a Sunday night game—Steelers at
Lions—competed with the World Series; Pittsburgh and Detroit’s MLB teams both missed the playoffs. The Thanksgiving game was Giants–Redskins, and
Vikings–Packers aired Saturday, Dec. 23, because Christmas Eve fell on Sunday. No games were flexed, including Week 17, for the first time
</item 10>

<item 11>
Super Bowl XXXIX
The 19 yard gain , and a roughing - the - passer penalty on Philadelphia defensive lineman Corey Simon on the same play , set up kicker Adam Vinatieri 's 22 -
yard field goal with 8 : 43 left in the game to increase the score 24 -- 14 in favor of New England . In all three Patriots ' Super Bowl wins in the decade ,
they held a double digit lead in the 4th quarter . The Eagles responded with a long McNabb completion to Owens . However , after reaching the New England 36 -
yard line , McNabb fired a pass over the head of Dorsey Levens , where Tedy Bruschi was waiting to intercept it at the Patriots 24 - yard line . At this point ,
there was only 7 : 20 to play in the game , with the Patriots still up by 10 points . The Eagles did force New England to punt , and got the ball back at their
own 21 - yard line , but with 5 : 40 left in the game . The Eagles then drove 79 yards in 13 plays , however they used a full huddle for the entire drive .
</item 11>

<item 12>
Super Bowl XXXIX
Head coach : Bill Belichick Coaches : Romeo Crennel Brian Daboll Jeff Davidson Ivan Fears Pepper Johnson Josh McDaniels Eric Mangini Matt Patricia Markus Paul
Dean Pees Dante Scarnecchia Brad Seely Cory Undlin Charlie Weis Mike Woicik New England Patriots Founded in 1960 Formerly the Boston Patriots ( 1960 -- 70 )
Based and headquartered in Foxborough , Massachusetts Franchise Franchise History Hall of Fame Patriot Place Seasons Players Coaches First - round draft picks
Starting quarterbacks Strategy Broadcasters Stadiums Nickerson Field Fenway Park Alumni Stadium Harvard Stadium Foxboro Stadium Gillette Stadium Culture Billy
Sullivan Robert Kraft Jonathan Kraft Pat Patriot Cheerleaders `` I 'm Shipping Up to Boston '' `` Crazy Train '' `` Your Love '' Patriot Reign Family Guy ``
Patriot Games '' `` 3 Acts of God '' `` Gronkowsbees '' `` Stunning and Brave '' ( South Park episode ) Lore Snowplow Game St. Louis Stallions Tuck Rule Game 16
- 0 Spygate 2007 game vs. New York Giants Helmet Catch Butt fumble Deflategate 28 -- 3 Philly Special Rivalries Buffalo Bills Miami Dolphins New York Jets
Baltimore Ravens Denver Broncos Indianapolis
</item 12>

<item 13>
Super Bowl XXXIX
It was the first time New England trailed during the entire postseason . On their ensuing drive , the Patriots moved the ball to the Eagles four - yard line ,
mainly on plays by running back Corey Dillon , who caught two screen passes for 29 yards and rushed for 25 . But quarterback Tom Brady fumbled the ball on a
fake handoff Play - action pass and Philadelphia defender Darwin Walker recovered it . However , the Eagles could not take advantage of the turnover and had to
punt after 3 plays . Eagles punter Dirk Johnson 's punt went just 29 yards , giving the Patriots the ball at Philadelphia 's 37 - yard line . The Patriots then
drove 37 yards to score on Brady 's 4 - yard pass to receiver David Givens with 1 : 10 remaining in the period , tying the game 7 -- 7 by halftime . It was only
the second halftime tie in Super Bowl history and the first time both of the game 's first two quarters ended tied .
</item 13>

<item 14>
Super Bowl XXXIX
Super Bowl XXXIX - wikipedia Super Bowl XXXIX Jump to : navigation , search Super Bowl XXXIX New England Patriots ( AFC ) Philadelphia Eagles ( NFC ) 24 21
Total NE 0 7 7 10 24 PHI 0 7 7 7 21 Date February 6 , 2005 ( 2005 - 02 - 06 ) Stadium Alltel Stadium , Jacksonville , Florida MVP Deion Branch , Wide Receiver
Favorite Patriots by 7 Referee Terry McAulay Attendance 78,125 Future Hall of Famers Patriots : None Eagles : Brian Dawkins , Terrell Owens Ceremonies National
anthem The combined choirs of the U.S. Military Academy , the U.S. Naval Academy , the U.S. Air Force Academy , and the U.S. Coast Guard Academy , and U.S. Army
Herald Trumpets .
</item 14>

<item 15>
Super Bowl XXXIX
The next year , the Patriots , having faltered down the stretch , entered those playoffs as the second seed behind the Broncos , who then defeated New England
in the AFC Title Game that year en route to a title of their own in Super Bowl 50 . Two years later , the Patriots , defending champions themselves from Super
Bowl LI , returned to repeat their title only to lose the aforementioned Super Bowl LII . Final statistics ( edit ) Sources : NFL.com Super Bowl XXXIX , Super
Bowl XXXIX Play Finder NE , Super Bowl XXXIX Play Finder Phi Statistical comparison ( edit ) New England Patriots Philadelphia Eagles First downs 21 24 First
downs rushing 6 First downs passing 14 18 First downs penalty Third down efficiency 4 / 12 9 / 16 Fourth down efficiency 0 / 0 0 / 0 Net yards rushing 112 45
Rushing attempts 28 17 Yards per rush 4.0 2.
</item 15>

<item 16>
The Eagles’ rivalry with Washington dates to 1934, when Washington—then called the Boston Redskins—beat Philadelphia 6–0. Washington leads the series 85–76–6;
play has been close since 2010, and Philadelphia swept Washington in 2017 for the first time since 2013. The Eagles and Steelers, both founded in 1933, were
division rivals through 1966. After division and conference realignments, Pittsburgh moved to the AFC in
</item 16>

<item 17>
Super Bowl XXXIX
The Patriots , who entered the Super Bowl after compiling a 14 -- 2 regular season record , became the first team since the 1997 -- 1998 Denver Broncos to win
consecutive Super Bowls . New England also became the second team after the Dallas Cowboys to win three Super Bowls in four years . The Eagles were making their
second Super Bowl appearance after posting a 13 -- 3 regular season record . The game was close throughout , with the teams battling to a 14 -- 14 tie by the
end of the third quarter . The Patriots then scored 10 points in the 4th quarter with Corey Dillon 's 2 - yard touchdown run and Adam Vinatieri 's 22 - yard
field goal . The Eagles then cut their deficit to 24 -- 21 , with quarterback Donovan McNabb 's 30 - yard touchdown pass to receiver Greg Lewis , with 1 : 48
remaining in the game but could not sustain the comeback . Overall , New England forced four turnovers , while Patriots wide receiver Deion Branch was named
Super Bowl MVP for recording 133 receiving yards and tied the Super Bowl record with 11 catches .
</item 17>

<item 18>
Philadelphia Eagles
Philadelphia Eagles . September 9 , 2016 . Retrieved September 17 , 2017 . Jump up ^ `` Philadelphia Eagles Team Capsule '' ( PDF ) . 2017 Official National
Football League Record and Fact Book . National Football League . August 22 , 2017 . Retrieved September 17 , 2017 . Jump up ^ `` Top 10 NFL Rivalries Of All
Time : No. 4 Giants - Eagles '' . Sports Illustrated . December 15 , 2005 . Retrieved September 17 , 2017 . Jump up ^ Chadiha , Jeffri ( October 31 , 2007 ) .
`` Ranking the NFL 's best rivalries : Where does Colts - Pats fit ? '' . ESPN.com . Retrieved April 12 , 2008 . Jump up ^ Bryan , Dave ( September 20 , 2016 )
. `` After 8 Straight Losses , Steelers Looking For Philadelphia Freedom Sunday Against Eagles '' . SteelersDepot.com . Retrieved September 17 , 2017 .
</item 18>

<item 19>
New England fell behind for the first time in its postseason run. After Corey Dillon helped drive the Patriots to Philadelphia’s 4-yard line, Tom Brady fumbled
and Eagles defender Darwin Walker recovered. Philadelphia went three-and-out, and a 29-yard punt gave New England possession at the Eagles’ 37. Brady then threw
a 4-yard touchdown to David Givens with 1:10 left in the half, tying the score 7–7. It was only the second halftime tie
</item 19>

<item 20>
Philadelphia Eagles
Foles had his best game since week 15 and threw for 352 passing yards and 3 touchdowns including an impressive flea flicker touchdown pass . This win marked the
franchise 's third Super Bowl appearance and a berth in Super Bowl LII for a 2005 rematch against Tom Brady and the New England Patriots . With Foles at the
helm , the Eagles started off the game strong , leading the Patriots 22 -- 12 at halftime . In the second half the Patriots gained momentum and for the first
time took the lead in the 4th quarter 33 -- 32 . The Eagles rallied back and scored an 11 - yard Touchdown to tight end Zach Ertz . Later the Eagles converted
on a 46 - yard field goal by Jake Elliott to lead 41 -- 33 . On the final play of the game with 9 seconds left , Brady threw a hail - mary pass directed toward
tight end Rob Gronkowski which was bobbled by Patrick Robinson before being dropped in the end - zone as time expired , securing the win for the Eagles 41 -- 33
, and ending the 58 - year long championship drought .
</item 20>
=== END ITEM id=102da957f152d190 ===
