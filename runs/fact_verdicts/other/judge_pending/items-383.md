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

=== ITEM id=d445fdb5626c44f8 ===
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
Shakespeare’s *Hamlet* survives in three differing early texts: the First Quarto (1603), Second Quarto (1604), and First Folio (1623), each containing material
absent from the others. Its complex structure and characters have prompted centuries of debate, especially over Hamlet’s delay in avenging his father and the
ethical, philosophical, and psychological motives behind it. Psychoanalytic and feminist criticism has explored unconscious desire and reassessed Ophelia and
Gertrude
</item 1>

<item 2>
Hamlet
It was probably one of Shakespeare 's most popular works during his lifetime , and still ranks among his most performed , topping the performance list of the
Royal Shakespeare Company and its predecessors in Stratford - upon - Avon since 1879 . It has inspired many other writers -- from Johann Wolfgang von Goethe and
Charles Dickens to James Joyce and Iris Murdoch -- and has been described as `` the world 's most filmed story after Cinderella '' . The story of Shakespeare 's
Hamlet was derived from the legend of Amleth , preserved by 13th - century chronicler Saxo Grammaticus in his Gesta Danorum , as subsequently retold by the 16th
- century scholar François de Belleforest . Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur - Hamlet , though some scholars
believe he himself wrote the Ur - Hamlet , later revising it to create the version of Hamlet we now have . He almost certainly wrote his version of the title
role for his fellow actor , Richard Burbage , the leading tragedian of Shakespeare 's time .
</item 2>

<item 3>
Hamlet
( father ) Mary Arden ( mother ) Gilbert Shakespeare ( brother ) Joan Shakespeare ( sister ) Edmund Shakespeare ( brother ) Richard Shakespeare ( grandfather )
John Hall ( son - in - law ) Thomas Quiney ( son - in - law ) Thomas Nash ( grandson - in - law ) * Shakespeare and other authors Lost William Shakespeare 's
Hamlet Characters Hamlet Claudius Gertrude Ghost Polonius Laertes Ophelia Horatio Rosencrantz and Guildenstern Fortinbras The Gravediggers Yorick Soliloquies ``
To be , or not to be '' `` Mortal coil '' `` What a piece of work is a man '' `` Speak the speech '' Words and phrases `` The lady doth protest too much ,
methinks '' `` Thy name is '' `` Primrose path '' Terminology Dumbshow Induction Quiddity Substitution Sources Criticism Legend of Hamlet The Spanish Tragedy Ur
- Hamlet Critical approaches Bibliographies Horwendill Saxo Grammaticus House of Gonzaga Damon and Pythias Influence Common phrases from Hamlet Hamlet in
popular culture References to Ophelia Language of flowers Human skull symbolism Performances Moscow Art Theatre ( 1911 -- 1912 )
</item 3>

<item 4>
Hamlet
Laurence Olivier 's 1948 moody black - and - white Hamlet won Best Picture and Best Actor Oscars , and is still , as of 2017 , the only Shakespeare film to have
done so . His interpretation stressed the Oedipal overtones of the play , and cast 28 - year - old Eileen Herlie as Hamlet 's mother , opposite himself , at 41
, as Hamlet . In 1953 , actor Jack Manning performed the play in 15 - minute segments over two weeks in the short - lived late night DuMont series Monodrama
Theater . New York Times TV critic Jack Gould praised Manning 's performance as Hamlet . Renowned Shakespearean actor - directors Sir John Gielgud , Sir
Laurence Olivier and Sir Kenneth Branagh consider the definitive rendition of the play to be the 1964 Soviet film Gamlet ( Russian : Гамлет ) based on a
translation by Boris Pasternak and directed by Grigori Kozintsev , with a score by Dmitri Shostakovich . Innokenty Smoktunovsky was cast in the role of Hamlet .
</item 4>

<item 5>
Hamlet
ISBN 978 - 0 - 521 - 60580 - 9 . Hortmann , Wilhelm ( 2002 ) . `` Shakespeare on the Political Stage in the Twentieth Century '' . In Wells , Stanley ; Stanton
, Sarah . The Cambridge Companion to Shakespeare on Stage . Cambridge Companions to Literature . Cambridge : Cambridge University Press . pp. 212 -- 29 . ISBN 0
- 521 - 79711 - X . Howard , Jean E. ( 2003 ) . `` Feminist Criticism '' . In Wells , Stanley ; Orlin , Lena . Shakespeare : An Oxford Guide . Oxford Guides .
Oxford : Oxford University Press . ISBN 0 - 19 - 924522 - 3 . Innes , Christopher ( 1983 ) . Edward Gordon Craig . Directors in Perspective . Cambridge :
Cambridge University Press . ISBN 0 - 521 - 27383 - 8 . Itzkoff , Dave ( 30 June 2009 ) . `` Donmar Warehouse 's ' Hamlet ' Coming to Broadway With Jude Law ''
.
</item 5>

<item 6>
Hamlet
Hamlet - wikipedia Hamlet Jump to : navigation , search This article is about the play by William Shakespeare . For other uses , see Hamlet ( disambiguation ) .
The American actor Edwin Booth as Hamlet , ca . 1870 The Tragedy of Hamlet , Prince of Denmark , often shortened to Hamlet ( / ˈhæmlɪt / ) , is a tragedy
written by William Shakespeare at an uncertain date between 1599 and 1602 . Set in Denmark , the play dramatises the revenge Prince Hamlet is called to wreak
upon his uncle , Claudius , by the ghost of Hamlet 's father , King Hamlet . Claudius had murdered his own brother and seized the throne , also marrying his
deceased brother 's widow . Hamlet is Shakespeare 's longest play , and is considered among the most powerful and influential works of world literature , with a
story capable of `` seemingly endless retelling and adaptation by others '' .
</item 6>

<item 7>
Hamlet
It was immortalised both on record and on a film that played in US theatres for a week in 1964 as well as being the subject of books written by cast members
William Redfield and Richard L. Sterne . Other New York portrayals of Hamlet of note include that of Ralph Fiennes 's in 1995 ( for which he won the Tony Award
for Best Actor ) -- which ran , from first preview to closing night , a total of one hundred performances . About the Fiennes Hamlet Vincent Canby wrote in The
New York Times that it was `` ... not one for literary sleuths and Shakespeare scholars . It respects the play , but it does n't provide any new material for
arcane debates on what it all means . Instead it 's an intelligent , beautifully read ... '' Stacy Keach played the role with an all - star cast at Joseph Papp
's Delacorte Theatre in the early 70s , with Colleen Dewhurst 's Gertrude , James Earl Jones 's King , Barnard Hughes 's Polonius , Sam Waterston 's Laertes and
Raúl Juliá 's Osric .
</item 7>

<item 8>
Hamlet
Firm evidence for specific early performances of the play is scant . What is known is that the crew of the ship Red Dragon , anchored off Sierra Leone ,
performed Hamlet in September 1607 ; that the play toured in Germany within five years of Shakespeare 's death ; and that it was performed before James I in
1619 and Charles I in 1637 . Oxford editor George Hibbard argues that , since the contemporary literature contains many allusions and references to Hamlet (
only Falstaff is mentioned more , from Shakespeare ) , the play was surely performed with a frequency that the historical record misses . All theatres were
closed down by the Puritan government during the Interregnum . Even during this time , however , playlets known as drolls were often performed illegally ,
including one called The Grave - Makers based on Act 5 , Scene 1 of Hamlet . Restoration and 18th century ( edit ) Title page and frontispiece for Hamlet ,
Prince of Denmark : A Tragedy . As it is now acted at the Theatres - Royal in Drury - Lane and Covent - Garden . London , 1776 The play was revived early in the
Restoration .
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
He is dethroned by the spectre of an actor , and we shall never be able to keep the usurper out of our dreams . Maurice Maeterlinck in La Jeune Belgique ( 1890
) . Shakespeare 's day to the Interregnum ( edit ) Shakespeare almost certainly wrote the role of Hamlet for Richard Burbage . He was the chief tragedian of the
Lord Chamberlain 's Men , with a capacious memory for lines and a wide emotional range . Judging by the number of reprints , Hamlet appears to have been
Shakespeare 's fourth most popular play during his lifetime -- only Henry IV Part 1 , Richard III and Pericles eclipsed it . Shakespeare provides no clear
indication of when his play is set ; however , as Elizabethan actors performed at the Globe in contemporary dress on minimal sets , this would not have affected
the staging . Firm evidence for specific early performances of the play is scant .
</item 10>

<item 11>
Hamlet
1 Act I 2.2 Act II 2.3 Act III 2.4 Act IV 2.5 Act V 3 Sources 4 Date 5 Texts 6 Analysis and criticism 6.1 Critical history 6.2 Dramatic structure 6.3 Length 6.4
Language 7 Context and interpretation 7.1 Religious 7.2 Philosophical 7.3 Psychoanalytic 7.4 Feminist 8 Influence 9 Performance history 9.1 Shakespeare 's day
to the Interregnum 9.2 Restoration and 18th century 9.3 19th century 9.4 20th century 9.5 21st century 9.6 Film and TV performances 9.7 Stage pastiches 10 Notes
and references 10.1 Notes 10.2 References 11 Sources 11.1 Editions of Hamlet 11.2 Secondary sources 12 External links 12.1 Texts 12.2 Analysis 12.3 Related
works Characters ( edit ) Main article : Characters in Hamlet Hamlet -- Son of the late King and nephew of the present King , Claudius .
</item 11>

<item 12>
Shakespeare’s *Hamlet* was likely popular in his lifetime and remains among the most performed plays, leading the Royal Shakespeare Company’s
Stratford-upon-Avon performance list since 1879. It inspired writers including Goethe, Dickens, Joyce, and Murdoch and is among the world’s most filmed stories.
Its plot derives from Saxo Grammaticus’s Amleth legend, retold by François de Belleforest. Shakespeare may also have adapted the earlier *Ur-Hamlet* and
</item 12>

<item 13>
Hamlet
London , 1776 The play was revived early in the Restoration . When the existing stock of pre-civil war plays was divided between the two newly created patent
theatre companies , Hamlet was the only Shakespearean favourite that Sir William Davenant 's Duke 's Company secured . It became the first of Shakespeare 's
plays to be presented with movable flats painted with generic scenery behind the proscenium arch of Lincoln 's Inn Fields Theatre . This new stage convention
highlighted the frequency with which Shakespeare shifts dramatic location , encouraging the recurrent criticism of his failure to maintain unity of place . In
the title role , Davenant cast Thomas Betterton , who continued to play the Dane until he was 74 . David Garrick at Drury Lane produced a version that adapted
Shakespeare heavily ; he declared : `` I had sworn I would not leave the stage till I had rescued that noble play from all the rubbish of the fifth act . I have
brought it forth without the grave - digger 's trick , Osrick , & the fencing match '' . The first actor known to have played Hamlet in North America is Lewis
Hallam . Jr.
</item 13>

<item 14>
Hamlet
Jr. , in the American Company 's production in Philadelphia in 1759 . David Garrick 's iconic hand gesture expresses Hamlet 's shock at the first sight of the
ghost ( artist : unknown ) . John Philip Kemble made his Drury Lane debut as Hamlet in 1783 . His performance was said to be 20 minutes longer than anyone else
's , and his lengthy pauses provoked the suggestion by Richard Brinsley Sheridan that `` music should be played between the words '' . Sarah Siddons was the
first actress known to play Hamlet ; many women have since played him as a breeches role , to great acclaim . In 1748 , Alexander Sumarokov wrote a Russian
adaptation that focused on Prince Hamlet as the embodiment of an opposition to Claudius 's tyranny -- a treatment that would recur in Eastern European versions
into the 20th century . In the years following America 's independence , Thomas Apthorpe Cooper , the young nation 's leading tragedian , performed Hamlet among
other plays at the Chestnut Street Theatre in Philadelphia , and at the Park Theatre in New York .
</item 14>

<item 15>
*Hamlet*, formally *The Tragedy of Hamlet, Prince of Denmark*, is a Shakespearean tragedy written around 1599–1602 and set in Denmark. Prince Hamlet is urged by
his father’s ghost to avenge the king’s murder by Hamlet’s uncle Claudius, who seized the throne and married the king’s widow. Shakespeare’s longest play, it is
regarded as a profoundly influential work of world literature, inspiring countless adaptations and retellings.
</item 15>

<item 16>
Hamlet
Booth played Hamlet for 100 nights in the 1864 / 5 season at The Winter Garden Theatre , inaugurating the era of long - run Shakespeare in America . In the
United Kingdom , the actor - managers of the Victorian era ( including Kean , Samuel Phelps , Macready , and Henry Irving ) staged Shakespeare in a grand manner
, with elaborate scenery and costumes . The tendency of actor - managers to emphasise the importance of their own central character did not always meet with the
critics ' approval . George Bernard Shaw 's praise for Johnston Forbes - Robertson 's performance contains a sideswipe at Irving : `` The story of the play was
perfectly intelligible , and quite took the attention of the audience off the principal actor at moments . What is the Lyceum coming to ? '' In London , Edmund
Kean was the first Hamlet to abandon the regal finery usually associated with the role in favour of a plain costume , and he is said to have surprised his
audience by playing Hamlet as serious and introspective .
</item 16>

<item 17>
After the Restoration, Hamlet became the only Shakespeare play secured by Davenant’s Duke’s Company and the first staged with movable scenery, prompting
criticism of its shifting locations. Thomas Betterton played Hamlet for decades; David Garrick later cut the gravedigger, Osric, and fencing match. Lewis Hallam
Jr. was the first known North American Hamlet (1759). John Philip Kemble’s lengthy performance and Sarah Siddons’s pioneering portrayal as Hamlet were notable.
Russian adaptations
</item 17>

<item 18>
Hamlet
Jenkins suggests that any personal satire may be found in the name `` Polonius '' , which might point to a Polish or Polonian connection . G.R. Hibbard
hypothesised that differences in names ( Corambis / Polonius : Montano / Raynoldo ) between the First Quarto and other editions might reflect a desire not to
offend scholars at Oxford University . Date ( edit ) John Barrymore as Hamlet ( 1922 ) `` Any dating of Hamlet must be tentative '' , cautions the New Cambridge
editor , Phillip Edwards . The earliest date estimate relies on Hamlet 's frequent allusions to Shakespeare 's Julius Caesar , itself dated to mid-1599 . The
latest date estimate is based on an entry , of 26 July 1602 , in the Register of the Stationers ' Company , indicating that Hamlet was `` latelie Acted by the
Lo : Chamberleyne his servantes '' . In 1598 , Francis Meres published his Palladis Tamia , a survey of English literature from Chaucer to its present day ,
within which twelve of Shakespeare 's plays are named .
</item 18>

<item 19>
Hamlet
In stark contrast to earlier opulence , William Poel 's 1881 production of the Q1 text was an early attempt at reconstructing the Elizabethan theatre 's
austerity ; his only backdrop was a set of red curtains . Sarah Bernhardt played the prince in her popular 1899 London production . In contrast to the ``
effeminate '' view of the central character that usually accompanied a female casting , she described her character as `` manly and resolute , but nonetheless
thoughtful ... ( he ) thinks before he acts , a trait indicative of great strength and great spiritual power '' . In France , Charles Kemble initiated an
enthusiasm for Shakespeare ; and leading members of the Romantic movement such as Victor Hugo and Alexandre Dumas saw his 1827 Paris performance of Hamlet ,
particularly admiring the madness of Harriet Smithson 's Ophelia . In Germany , Hamlet had become so assimilated by the mid-19th century that Ferdinand
Freiligrath declared that `` Germany is Hamlet '' . From the 1850s , the Parsi theatre tradition in India transformed Hamlet into folk performances , with
dozens of songs added .
</item 19>

<item 20>
Meres’s omission of *Hamlet* suggests it was not yet written, though the “little eyases” allusion and War of the Theatres support a 1601 date; Katherine
Duncan-Jones favors 1600–01 but reads the allusion as playful praise of John Marston. Shakespeare likely wrote Hamlet for Richard Burbage, and the play was
highly popular. Documented performances include Sierra Leone in 1607, Germany soon after Shakespeare’s death, and royal court
</item 20>
=== END ITEM id=d445fdb5626c44f8 ===

=== ITEM id=ab3b63fc9861cc1a ===
Gold sentences and facts:
Sentence 0: Each state controls where it administers its bar exam . Because the MBE ( below ) is a standardized test , it must be administered on the same day across the country . That day occurs twice a year as the last Wednesday in July and the last Wednesday in February . Two states , Delaware and North Dakota , may administer their bar exams only once , in July , if they do not have enough applicants to merit a second sitting . North Dakota requires ten applicants in order to administer the February exam . Most bar exams are administered on consecutive days . Louisiana is the exception , with the Louisiana Bar Exam being a three - day examination on Monday , Wednesday and Friday . Also , Louisiana 's examination is the longest in the country in terms of examination time , with seven hours on Monday and Wednesday and seven and one half hours on Friday for a total of 21.5 hours of testing . Montana 's bar examination also occurs over a three - day period , with a total of 18 hours of testing . The bar exams in Delaware , Nevada , Ohio , South Carolina , and Texas are also three days long . The California bar exam moved to a two - day format beginning with the July , 2017 exam .
  Fact 0.0: Each state controls where it administers its bar exam.
  Fact 0.1: The MBE is a standardized test.
  Fact 0.2: The MBE must be administered on the same day across the country.
  Fact 0.3: The MBE day occurs twice a year.
  Fact 0.4: The MBE day is the last Wednesday in July and the last Wednesday in February.
  Fact 0.5: Delaware and North Dakota may administer their bar exams only once, in July.
  Fact 0.6: Delaware and North Dakota may do this if they do not have enough applicants to merit a second sitting.
  Fact 0.7: North Dakota requires ten applicants in order to administer the February exam.
  Fact 0.8: Most bar exams are administered on consecutive days.
  Fact 0.9: Louisiana is the exception to consecutive-day bar exams.
  Fact 0.10: The Louisiana Bar Exam is a three-day examination on Monday, Wednesday and Friday.
  Fact 0.11: Louisiana's examination is the longest in the country in terms of examination time.
  Fact 0.12: Louisiana's examination has seven hours on Monday and Wednesday.
  Fact 0.13: Louisiana's examination has seven and one half hours on Friday.
  Fact 0.14: Louisiana's examination totals 21.5 hours of testing.
  Fact 0.15: Montana's bar examination occurs over a three-day period.
  Fact 0.16: Montana's bar examination totals 18 hours of testing.
  Fact 0.17: The bar exams in Delaware, Nevada, Ohio, South Carolina, and Texas are three days long.
  Fact 0.18: The California bar exam moved to a two-day format beginning with the July 2017 exam.
Sentence 1: To refresh their memory on `` black - letter rules '' tested on the bar , most students engage in a regimen of study ( called `` bar review '' ) between graduating from law school and sitting for the bar . For bar review , most students in the United States attend a private bar review course which is provided by a third - party company and not their law school .
  Fact 1.0: Most students engage in a regimen of study called bar review.
  Fact 1.1: Bar review is done to refresh memory on black-letter rules tested on the bar.
  Fact 1.2: Bar review is done between graduating from law school and sitting for the bar.
  Fact 1.3: For bar review, most students in the United States attend a private bar review course.
  Fact 1.4: The private bar review course is provided by a third-party company.
  Fact 1.5: Most students in the United States do not take their bar review course from their law school.

Retrieved items:
<item 1>
Bar examination
Criminal law , employment law , constitution law , administrative law , and tax law . Civil procedure law , bankruptcy and business reorganization law , and the
system of the court of justice . And Criminal procedure law , human rights , and law on the evidence . Each part has 10 essay questions . The pass mark is 50 .
The parts 1 - 2 are usually taken in October and the rest are usually taken in March . One does not need to pass all four parts in one year . After passing all
the written exams , there is an oral exam . Around 10,000 bar students sit the exam each year . In 2013 , 1,231 students were called to the bar , 111 of whom
did it in only one year . Quite confusingly with international norms , students called to the bar are referred to as netibandit ( เนติบัณฑิต ) , which gets
translated into English as Barrister - at - Law . The Thai legal profession , however , is a fused one and those with lawyer licenses are able to practice both
as barristers and solicitors in the British / Commonwealth sense .
</item 1>

<item 2>
Bar examination
The exam is divided in two stages -- the first consists of 80 multiple choice questions covering all disciplines ( Ethics , Human Rights , Philosophy of Law ,
Constitutional Law , Administrative Law , Civil Law , Consumer Law , Civil Procedure Law , Criminal Law , Criminal Procedure Law , Labour Law and Labour
Procedure Law ) . The candidate must score at least 40 questions correctly to proceed to the second part of the exam , four essay questions and a drafting
project ( motion , opinion or claim document ) in Civil Law ( including Consumer Law ) , Labour Law , Criminal Law , Administrative Law , Constitutional Law ,
Corporate Law or Tax Law , and their respective procedures . The Bar examination can be taken on the graduation year . Success in the examination allows one to
practice in any court or jurisdiction of the country . Canada ( edit ) In Canada , admission to the bar is a matter of provincial or territorial jurisdiction .
All provinces except for Québec follow a common law tradition . Lawyers in every common law province are qualified as both barristers and solicitors , and must
pass a Barristers ' Examination and Solicitors ' Examination administered by the Law Society that governs the legal profession in their respective province or
territory .
</item 2>

<item 3>
Bar examination
The common law provinces all require prospective lawyers to complete a term of articles ( usually 10 months ) after graduation from law school during which they
work under the supervision of a qualified lawyer . The bar exams may be taken after graduation from law school , but before the commencement of articling , or
may be taken during or after articling is completed . Once the barristers ' and solicitors ' exams have been passed and the term of articles is successfully
completed , students may then be called the bar and admitted to the legal profession as lawyers ( barristers and solicitors ) . People 's Republic of China (
edit ) Main article : State Judicial Exam England and Wales ( edit ) Since the UK has a separated legal profession , Law graduates in England and Wales can take
examinations to qualify as a Barrister or a Solicitor by either undertaking the BPTC or the LPC respectively . These courses are the vocational part of the
training required under the Bar Association and The Law Society rules and are either undertaken on a full - time basis for one year or on a part - time basis
over two years .
</item 3>

<item 4>
Bar examination
Other states split the integrated bar membership and the admissions agency into different bodies within the judiciary ; in Texas , the Board of Law Examiners is
appointed by the Texas Supreme Court and is independent from the integrated State Bar of Texas . The bar examination in most U.S. states and territories is at
least two days long ( a few states have three - day exams ) and usually consists of : Essay questions : Essentially all jurisdictions administer several such
questions that test knowledge of general legal principles , and may also test knowledge of the state 's own law ( usually subjects such as wills , trusts and
community property , which always vary from one state to another ) . Some jurisdictions choose to use the Multistate Essay Examination ( MEE ) , drafted by the
NCBE since 1988 , for this purpose . Others may draft their own questions with this goal in mind , while some states both draft their own questions and use the
MEE . Some jurisdictions administer complicated questions that specifically test knowledge of that state 's law . Multistate standardized examinations ( below )
When exams occur ( edit ) Each state controls where it administers its bar exam .
</item 4>

<item 5>
Bar examination
Because the MBE ( below ) is a standardized test , it must be administered on the same day across the country . That day occurs twice a year as the last
Wednesday in July and the last Wednesday in February . Two states , Delaware and North Dakota , may administer their bar exams only once , in July , if they do
not have enough applicants to merit a second sitting . North Dakota requires ten applicants in order to administer the February exam . Most bar exams are
administered on consecutive days . Louisiana is the exception , with the Louisiana Bar Exam being a three - day examination on Monday , Wednesday and Friday .
Also , Louisiana 's examination is the longest in the country in terms of examination time , with seven hours on Monday and Wednesday and seven and one half
hours on Friday for a total of 21.5 hours of testing . Montana 's bar examination also occurs over a three - day period , with a total of 18 hours of testing .
The bar exams in Delaware , Nevada , Ohio , South Carolina , and Texas are also three days long . The California bar exam moved to a two - day format beginning
with the July , 2017 exam .
</item 5>

<item 6>
Bar examination
After the first juristic examination , candidates that wish to fully qualify must participate in a two - year practical training period ( Referendariat )
including practical work as judge , prosecutor , and attorney . At the end of this training , candidates must take and pass the Second State Examination (
Zweites Staatsexamen ) . This examination , if passed , allows successful participants to enter the bar as attorney , to become judges and to become state
attorneys . All careers have the same legal training ( Einheitsjurist ) , even though some careers require additional training ( namely public notaries and
patent lawyers ) . Ghana ( edit ) To become a lawyer in Ghana , you have to study law at any university that offers the Bachelor of Laws degree . After
completing the four year law degree , graduands can apply to be enrolled at the Ghana School of Law . Following two years of professional training , successful
students can take their bar examination . Upon passing the bar examination , an induction and calling to the bar ceremony is held for all graduating students .
Hungary ( edit ) In Hungary , the Bar Examination is called `` Jogi Szakvizsga '' , can be translated as `` Legal Profession Examination '' .
</item 6>

<item 7>
Bar examination
Controversy ( edit ) Arguments against bar exams ( edit ) A statement by the Society of American Law Teachers ( SALT ) articulates many criticisms of the bar
exam. . The SALT statement , however , does propose some alternative methods of bar admission that are partially test - based . A response to the SALT statement
was made by Suzanne Darrow - Kleinhau in The Bar Examiner Arguments for alternatives to the bar exam ( edit ) The NCBE published an article in 2005 addressing
alternatives to the bar exam , including a discussion of the Daniel Webster Scholar Honors Program , an alternate certification program introduced at the
University of New Hampshire School of Law ( formerly Franklin Pierce Law Center ) in that year . See also ( edit ) Bar Review Bar association IRAC for essay
tips and strategies References ( edit ) Jump up ^ `` OAB registra recorde de aprovação no 5o Exame de Ordem : quase 25 % - Educação - iG '' .
Ultimosegundo.ig.com.br . Archived from the original on 2016 - 03 - 04 . Retrieved 2017 - 01 - 23 .
</item 7>

<item 8>
Bar examination
Retrieved 2 May 2015 . Jump up ^ 54 JOURNAL OF LEGAL EDUCATION 442 -- 458 Jump up ^ Suzanne Darrow - Kleinhau , `` A Response to Criticism of the Bar Exam '' ,
The Bar Examiner , May 2005 `` Archived copy '' ( PDF ) . Archived from the original on December 3 , 2010 . Retrieved 2011 - 02 - 17 . CS1 maint : BOT :
original - url status unknown ( link ) External links ( edit ) National Conference of Bar Examiners : Makers of the Multistate Bar Exam The Louisiana Supreme
Court Committee on Bar Admission NDL : 00570925 Retrieved from `` https://en.wikipedia.org/w/index.
</item 8>

<item 9>
Bar examination
Int'l L.J. 377 , 392 ( 2006 ) . This article contrasts American bar review courses against the 18 - month cram schools used in Japan , Germany , Korea , and
Taiwan , and argues that the short length of American bar review is due to the superior pedagogical methods of American law schools and the American tradition
of relatively easy access to the legal profession ( in comparison to most countries ) . Jump up ^ Wayne L. Anderson and Marilyn J. Headrick , The Legal
Profession : Is it for you ? ( Cincinnati : Thomson Executive Press , 1996 ) , 103 . Jump up ^ `` About NCBE '' . NCBE . Archived from the original on 2017 - 01
- 23 . Retrieved 2017 - 01 - 23 . Jump up ^ Bar Admissions statistics PDF ( accessed April 21 , 2009 ) Archived October 10 , 2008 , at the Wayback Machine .
Jump up ^ Cassens Weiss , Debra ( 2010 - 04 - 29 ) . `` With Missouri Move , Idea of Uniform Bar Exam Finally Gets Legs '' . ABA Journal .
</item 9>

<item 10>
Bar examination
To be called to the Singaporean Bar , all law graduates must complete the following : Sit for , and pass the Singapore Bar Examinations ( Part B) . Completed a
six - month training contract known as the Practice Training Contract with a local law firm , or practice . Subject to an order from Court , legal trainees who
have completed at least three months of their Practice Training Contract , as well as sat for and passed the Singapore Bar Examinations ( Part B ) , are able to
seek partial admission to the Bar . By applying to the Court to be part - called , candidates are granted the right to appear before the Court in specific
circumstances . In addition , all law graduates of non-Singaporean university must complete the following additional requirements : Sit for , and pass the
Singapore Bar Examinations ( Part A ) . The five subjects which are offered in this exam are , Administrative and Constitutional Law , Company Law , Criminal
Law , Evidence , and Land Law . All foreign university graduates are required to pass this exam to prove competence in Singaporean law . Part A of the Bar
Examinations are administered by SILE as well .
</item 10>

<item 11>
Bar examination
The MEE and MPT , as uniform though not standardized tests , also must be administered on the same day across the country -- specifically the day before the MBE
. Preparation for the exam ( edit ) Most law schools teach students common law and how to analyze hypothetical fact patterns like a lawyer , but do not
specifically prepare law students for any particular bar exam . Only a minority of law schools offer bar preparation courses . To refresh their memory on ``
black - letter rules '' tested on the bar , most students engage in a regimen of study ( called `` bar review '' ) between graduating from law school and
sitting for the bar . For bar review , most students in the United States attend a private bar review course which is provided by a third - party company and
not their law school . Multistate standardized Examinations ( edit ) The National Conference of Bar Examiners ( NCBE ) is a U.S. based non-profit organization
that develops national ( `` multistate '' ) standardized tests for admission to the bar in individual states . The organization was founded in 1931 .
</item 11>

<item 12>
Bar examination
The eight practice areas covered in the examination include , Civil Law Practice , Criminal Law Practice , Ethics and Professional Responsibility , Family Law
Practice , Real Estate Practice , Insolvency Practice , and two electives to be chosen from a list of elective subjects offered , such as , Mediation ,
Arbitration , and Intellectual Property . In Singapore , the legal profession is a fused profession , granting the professional qualification of an ' Advocate
and Solicitor ' to any successful candidate of the Bar Examinations and its practical requirements . To qualify as a candidate for the Bar Examinations , an
aspiring candidate must first be a graduate from a law school or university that is on the approved list of schools mandated by the Ministry of Law . The three
universities based in Singapore offering a Bachelor of Laws degree are , National University of Singapore , Singapore Management University , and Singapore
University of Social Sciences . There are presently twenty - seven ( 27 ) foreign universities offering an approved Bachelor of Laws degree on the list ,
hailing from four countries , United Kingdom , Australia , New Zealand , and the United States of America .
</item 12>

<item 13>
Bar examination
Retrieved 2017 - 01 - 23 . Jump up ^ California Bar Background information , accessed April 21 , 2009 Archived May 10 , 2009 , at the Wayback Machine . Jump up
^ William Burnham , Introduction to the Law and Legal System of the United States , 4th ed . ( St. Paul : Thomson West , 2006 ) , 135 . Jump up ^ LaCrosse ,
Nikki ( 2011 - 11 - 25 ) . `` ' Guidelines on Reciprocity or ' Admission on Motion ' among the States as per American Bar Association ' '' . LawCrossing.com .
Archived from the original on 2017 - 01 - 23 . Retrieved 2017 - 01 - 23 . Jump up ^ Mark E. Steiner , `` International Conference on Legal Education Reform :
Cram Schooled '' , 24 Wis . Int'l L.J. 377 , 392 ( 2006 ) .
</item 13>

<item 14>
Bar examination
The new law school system that began in 2009 allows only the graduates of a law school to apply for the bar exam . Malaysia ( edit ) Main article : Certificate
in Legal Practice ( Malaysia ) Philippines ( edit ) The Philippine Bar Examination is administered once every year on the four Sundays of November ( September
before 2011 ) . It covers eight areas of law : political law , labor law and social legislation , criminal law , civil law , commercial law , taxation law ,
remedial law , and legal ethics and practical exercises . Poland ( edit ) In Poland , the bar examination is taken after graduating from a law faculty at a
university . It allows a person to undertake practice , the duration of which varies depending on the specialization . After the practical period applicants
must pass the exam held by the Professional Chambers with assistance from some members of the Ministry of Justice . Singapore ( edit ) The Singapore Bar
Examination ( Part B) is administered once every year , usually over the course of four days . The exam is generally held on the last week of November , and is
administered by the Singapore Institute of Legal Education ( SILE ) .
</item 14>

<item 15>
Bar examination
1 Uniform Bar Examination ( UBE ) 19.2. 2 Multistate Bar Examination ( MBE ) 19.2. 2.1 Description 19.2. 2.2 Average scores 19.2. 2.3 Transfer of MBE scores
19.2. 3 Multistate Essay Examination ( MEE ) 19.2. 4 Multistate Performance Test ( MPT ) 19.2. 5 Multistate Professional Responsibility Examination ( MPRE )
19.3 Non-standardized examinations 19.4 Controversy 19.4. 1 Arguments against bar exams 19.4. 2 Arguments for alternatives to the bar exam 20 See also 21
References 22 External links Brazil ( edit ) The Order of Attorneys of Brazil ( Ordem dos Advogados do Brasil ) , the Brazilian Bar association , administers a
bar examination nationwide two to three times a year ( usually in January , March and September ) .
</item 15>

<item 16>
Bar examination
As of January 2017 , the Uniform Bar Examination Jurisdictions are ( date of first UBE administration in parentheses ) : Alabama ( July 2011 ) Alaska ( July
2014 ) Arizona ( July 2012 ) Colorado ( February 2012 ) Connecticut ( January 2017 ) District of Columbia ( January 2016 ) Idaho ( February 2012 ) Iowa (
February 2016 ) Kansas ( February 2016 ) Maine ( July 2017 ) Massachusetts ( January 2018 ) Minnesota ( February 2014 ) Missouri ( February 2011 ) Montana (
July 2013 ) Nebraska ( February 2013 ) New Hampshire ( February 2014 ) New Jersey ( February 2016 ) New Mexico ( January 2016 ) New York ( July 2016 ) North
Dakota ( February 2011 ) Oregon ( January 2017 ) South Carolina ( January 2017 ) Utah ( February 2013 ) Vermont ( January 2016 ) Washington ( July 2013 ) West
Virginia ( January 2017 ) Wyoming ( July 2013 ) Multistate bar examination ( MBE ) ( edit ) The Multistate Bar Examination ( MBE ) is a standardized ,
</item 16>

<item 17>
Bar examination
This exam is composed of three parts : Criminal Law , Criminal Procedural Law and Law of Criminal Enforcement Civil Law , Civil Procedural Law and Business Law
Constitutional Law , Administrative Law , Labor Law , Social Security Law and Law of the European Union . After passing these exams the candidate can practice
law as an attorney - at - law / barrister or as a secretary / judge at the court or as a prosecutor at the public prosecutor 's office or in - house legal
counsel or may operate individually at any field of law . Ireland ( edit ) The bar exams in Ireland are the preserve of the Honorable Society of King 's Inns ,
which runs a series of fourteen exams over ten weeks , from March to June each year , for those enrolled as students in its one - year Barrister - at - Law
degree course . These exams cover such skills as advocacy , research and opinion writing , consulting with clients , negotiation , drafting of legal documents
and knowledge of civil and criminal procedure . For those who fail to meet the requisite 50 % pass mark , repeats are held in the following August and September
.
</item 17>

<item 18>
Bar examination
Part A of the Bar Examinations are administered by SILE as well . All foreign university graduates are also required to complete an additional six - month
training known as the Relevant Legal Training , to prove practical competence with a local law firm , or practice . Both the Relevant Legal Training , and the
Singapore Bar Examinations ( Part A ) must be completed by a candidate before said candidate is allowed to commence either their Practice Training Contract , or
sit for the Singapore Bar Examinations ( Part B) . South Africa ( edit ) See Legal education : South Africa . Thailand ( edit ) In Thailand , the bar
examination is different from the lawyer licence . To practice law as a lawyer , i.e. to speak in the court , one must pass a lawyer licence examination and
does not need to be called to the bar . People take the bar examination to become qualified to take a judge or public prosecutor examination . To be called to
the bar , one must pass the written exams consisting of four parts as follows . Civil and commercial law , intellectual property law , and international trade
law . Criminal law , employment law , constitution law , administrative law , and tax law .
</item 18>

<item 19>
Bar examination
A logbook signed by the judge on the bench has to certify their weekly attendance . By the end of the eighteenth month , they are eligible to apply to take the
Final Bar Exam by submitting their case summaries , the logbook and a research work pre-approved by the Bar . It is noteworthy , however , that during these
eighteen months , Trainees are eligible to have a limited practice of law under the supervision of their supervising Attorney . This practice does not include
Supreme Court eligible cases and certain criminal and civil cases . Candidates will be tested on Civil law , Civil Procedure , Criminal law , Criminal Procedure
, Commercial Law , Notary ( including rules pertaining Official Documents , Land & Real Estate registrations and regulations etc . ) . Each exam takes two days
, a day on oral examination in front of a judge or an attorney , and a day of essay examination , in which they will be tested on hypothetical cases submitted
to them . Successful applicants will be honoured with the title of `` First Degree Attorney '' , after they take the oath and can practice in all courts of the
country including the Supreme Court . Those who fail must redo the apprenticeship program in full or in part before taking the Final Bar Exam again .
</item 19>

<item 20>
Bar examination
Bar examination - wikipedia Bar examination Jump to : navigation , search For other non-legal uses , see Bar ( disambiguation ) . For the broader meaning of ``
bar '' in legal contexts , see Bar ( law ) . This article possibly contains original research . Please improve it by verifying the claims made and adding inline
citations . Statements consisting only of original research should be removed . ( November 2017 ) ( Learn how and when to remove this template message ) A bar
examination is a test intended to determine whether a candidate is qualified to practice law in a given jurisdiction . Contents ( hide ) 1 Brazil 2 Canada 3
People 's Republic of China 4 England and Wales 5 France 6 Germany 7 Ghana 8 Hungary 9 Ireland 10 Iran 11 Japan 12 Korea ( South ) 13 Malaysia 14 Philippines 15
Poland 16 Singapore 17 South Africa 18 Thailand 19 United States 19.1 When exams occur 19.1. 1 Preparation for the exam 19.2 Multistate standardized
examinations 19.2. 1 Uniform Bar Examination ( UBE ) 19.2.
</item 20>
=== END ITEM id=ab3b63fc9861cc1a ===

=== ITEM id=c7c04e5dcc57ce82 ===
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
28 `` Episode Three '' Catherine Morshead Julian Fellowes 6 October 2013 ( 2013 - 10 - 06 ) 11.86 April 1922 . A house party is held , including a performance
by Dame Nellie Melba ( Kiri Te Kanawa ) . Carson feels it is inappropriate for an ' Australian singer ' -- however eminent -- to dine with the family , and
proposes to serve her dinner in her bedroom ; Cora is outraged , and insists Dame Nellie join them . Lady Mary renews an acquaintance with the suave Lord
Gillingham , who flirts with her . Lord Gillingham 's valet Mr Green is overly - familiar with Anna , and during Dame Nellie 's performance he violently
assaults and rapes her in the servants ' hall . Another guest , Lord Sampson , wins heavily at poker ; Mr Gregson , Edith 's publisher friend , believes him to
be a card sharp , and uses his own poker skills to win back everyone 's money . Tom feels uncomfortable amongst all the toffs ; Edna takes advantage by getting
him drunk and sneaking into his bedroom afterwards .
</item 1>

<item 2>
List of Downton Abbey episodes
Molesley and Baxter take a photo of Bates to different pubs in York , and find the one where he had lunch on the day in question , proving he was not in London
when Green was killed . The witness who identified Anna becomes uncertain , and she is released on bail . A big Christmas party is held for the Downton
household . It also serves as a goodbye party for Tom , who has found work as a writer in America and will be taking his daughter Sybbie with him . Bates
returns and enjoys a tender reunion with Anna . During a private break , Violet confesses to Isobel that she and Prince Kuragan had attempted to run away
together . Series 6 ( 2015 ) ( edit ) The sixth series premiered on 20 September 2015 in the UK and on 3 January 2016 in the United States . This series was the
last , the 2015 Christmas special titled `` The Finale '' . Due to increasingly popular ratings worldwide , a film is said to be in production . Series 6 No .
overall No.
</item 2>

<item 3>
List of Downton Abbey episodes
With the future of Downton hanging in the balance , Mary and the Dowager Countess conspire to show Downton at its grandest to persuade Mrs Levinson to give
Downton more money and save them from financial ruin . Their attempts are impeded by the oven breaking down , giving Mrs Levinson a chance to take over running
the party herself in radical fashion . She reveals , when finally asked for help , that though she will `` entertain them in New York '' she can not provide
them with money , as her own late husband tied it up in the estate , much as Violet 's did . She tells them they have to adapt to the changing world , and
states her intent to return to America . Meanwhile downstairs , O'Brien and Thomas wage war against one another due to Alfred 's recent promotion to valet to
Matthew , whilst Mrs Levinson 's maid takes a shine to Alfred . Mrs Hughes faces a cancer scare that she shares only with Mrs Patmore and Doctor Clarkson , and
Isobel Crawley finds that Ethel has become a prostitute .
</item 3>

<item 4>
List of Downton Abbey episodes
List of Downton Abbey episodes - Wikipedia List of Downton Abbey episodes Jump to : navigation , search This article 's plot summaries may be too long or
excessively detailed . Please help improve them by removing unnecessary details and making them more concise . ( January 2016 ) ( Learn how and when to remove
this template message ) Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece .
It first aired on ITV in the United Kingdom on 26 September 2010 , and on PBS in the United States on 9 January 2011 , as part of the Masterpiece Classic
anthology . Six series have been made , the sixth airing in the autumn of 2015 in the UK and Ireland , and in January 2016 in the United States . On 26 March
2015 , the sixth series was confirmed to be the final series , with the final episode airing in the UK on 25 December 2015 on ITV . During the course of the
programme , 52 episodes of Downton Abbey aired over six series .
</item 4>

<item 5>
List of Downton Abbey episodes
However , Mary and the rest of the family defend Branson 's decision . To repair Cora and Robert 's marriage , Violet pressures Dr Clarkson into retracting his
assertion that Sybil might have survived had she undergone a Caesarean section ; he tells Cora and Robert that Sybil would have died either way , and Cora
forgives Robert . Anna finds evidence that might prove Bates innocent , but another prisoner threatens his chances of freedom , after Bates threatens the inmate
. Nevertheless , George Murray is able to get Bates a release date . Daisy is upset that Alfred is paying a lot of attention to Ivy . Ethel prepares a luncheon
for the Crawley women and gets Mrs Patmore to help . When Lord Grantham finds out about the luncheon , he is outraged that Isobel would let a former prostitute
serve lunch to his family . However , Cora and the women ignore his protests . 23 7 `` Episode Seven '' David Evans Julian Fellowes 28 October 2012 ( 2012 - 10
- 28 ) 11.82 July 1920 . Bates is freed from prison , to the resentment of Thomas .
</item 5>

<item 6>
List of Downton Abbey episodes
overall No. in series Title Directed by Written by Original air date UK viewers ( millions ) 26 `` Episode One '' David Evans Julian Fellowes 22 September 2013
( 2013 - 09 - 22 ) 11.96 February 1922 . Six months on , a distraught Lady Mary mourns Matthew , and feels little motherly love for baby George , now six months
old . Lord Grantham and Branson dispute the management of the estate and struggle to pay death duties . Miss O'Brien suddenly leaves to serve Lady Flintshire ,
on her way to India . Needing a maid in a hurry , Cora hires former maid Edna , who has trained as a lady 's maid , on the strength of the reference which Tom
persuaded Mrs Hughes to give her ; Carson and Mrs Hughes see trouble ahead , and warn Tom to keep his distance . Miss West , the nanny of George and Sybbie ,
Mary 's son and Tom 's daughter , respectively , acts insolently with Thomas , and the underbutler lets Cora know of her tendency to leave them to their own
devices .
</item 6>

<item 7>
List of Downton Abbey episodes
Seeing Marigold upsets Mrs Drewe , prompting her to kidnap the girl during the show ; her husband persuades her to return Marigold , and then decides it would
be best if they moved away . Robert is distressed , because of their long and loyal service , but he reluctantly agrees . 46 `` Episode Three '' Philip John
Julian Fellowes 4 October 2015 ( 2015 - 10 - 04 ) 10.04 May 1925 . Mrs Patmore tells Cora that Mrs Hughes is unhappy with having her wedding breakfast in
Downton 's hall . Cora forces a meeting with the family so that Mrs Hughes can explain . Cora supports her , so Carson relents . Violet tries to get Robert to
support her view on the hospital merger ; things get nasty at a Board meeting , and an annoyed Isobel is rude to Dr Clarkson . Edith and her editor continue to
argue ; she dismisses him after she can no longer tolerate his insults . Fortunately , she meets an old acquaintance , Bertie Pelham , who suggests he help her
and her staff finish the issue which is due the next morning .
</item 7>

<item 8>
List of Downton Abbey episodes
Series 6 No . overall No. in series Title Directed by Written by Original air date UK viewers ( millions ) 44 `` Episode One '' Minkie Spiro Julian Fellowes 20
September 2015 ( 2015 - 09 - 20 ) 10.32 April 1925 . Big changes are afoot . Robert anticipates having to cut costs and reduce staff , worrying Carson . Mrs
Hughes , nervous she will be embarrassed when performing her wifely duties after marrying Carson , asks Mrs Patmore to sound him out ; after much embarrassment
, Carson says he expects them to have a full marriage , which reassures Mrs Hughes . The local hospital is threatened with a take - over by the larger County
Hospital ; the board is split , with Violet objecting , and Isobel approving in the name of efficiency . Rita Bevan , a former chambermaid at the hotel where
Mary and Lord Gillingham stayed , attempts to blackmail Mary by exposing their tryst .
</item 8>

<item 9>
List of Downton Abbey episodes
Mary confronts Blake about this ; he replies that he wanted to win her by himself -- it will be a fair fight with Gillingham . Edith has given birth to a girl .
Rosamund arranged the child 's adoption in Switzerland , but against Rosamund 's protestations , Edith reverts to her original plan and arranges the baby girl
's placement with a tenant farmer , Mr Drewe of Yew Tree Farm , keeping her parentage secret , due to the girl 's illegitimacy . It is reported that Gregson was
last seen confronting political thugs in brown shirts . Harold is impressed by the food served and requests his valet Ethan find an English cook for his
American household . Attracted to Daisy , Ethan offers her the job , but she declines ; Ivy volunteers instead . The Countess offers the servants a fun day out
; Carson is persuaded by Mrs Hughes to choose a day at the seaside . Thomas makes a last effort to squeeze Miss Baxter for scandal but , encouraged by Molesley
's support , she defies him . Mrs Hughes entices Carson to go wading in the surf , holding her hand for support .
</item 9>

<item 10>
List of Downton Abbey episodes
The farmer 's son appeals directly to Lord Grantham , who agrees he can continue to farm . Cora has to persuade a nervous Mrs Patmore to exchange their ice -
box for a refrigerator . Edith visits a London doctor . Tom considers moving to America . Bates continues to pressure Anna to explain her behaviour . He tells
Mrs Hughes he will resign if she refuses to tell him the truth about Anna ; Mrs Hughes tells him that a stranger broke into the servants ' hall and raped Anna .
Bates tells Anna that he loves her more than ever , and they reconcile . When Mrs Hughes tells him she is happy the matter is all over , Bates makes it clear
that it is not -- he suspects Green committed the crime . The Dowager Countess employs a new gardener as a favour to Mrs Crawley but suspects that he stole
items while working inside the house . 31 6 `` Episode Six '' Philip John Julian Fellowes 27 October 2013 ( 2013 - 10 - 27 ) 11.54 June 1922 . Alfred leaves
Downton when he wins a place for the Ritz chef training after another candidate drops out .
</item 10>

<item 11>
List of Downton Abbey episodes
Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 52 `` The Finale '' Michael Engler Julian Fellowes 25
December 2015 ( 2015 - 12 - 25 ) 11.22 29 September -- 31 December 1925 : Carson fumbles serving dinner when his hands begin shaking , suffering from an
unspecified hereditary disease his family called ' the palsy ' . Thomas secures a job with an elderly couple with a staff of only three , but is unhappy there .
Edith offers to expand Spratt 's magazine column to a whole page ; Denker discovers Spratt 's secret , and tries to get him dismissed by revealing it to the
Dowager Countess , but she finds the column jolly amusing and keeps him on . Molesley leaves service when the Headmaster offers him a teaching position , plus a
cottage ; upon parting , he and Baxter finally express their mutual romantic affection . Lord Merton tells Isobel he suffers from pernicious anaemia , but still
wants to marry her .
</item 11>

<item 12>
List of Downton Abbey episodes
45 Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 16 `` Christmas at Downton Abbey '' Brian Percival
Julian Fellowes 25 December 2011 ( 2011 - 12 - 25 ) 12.11 Series 3 ( 2012 ) ( edit ) ITV confirmed the commissioning of a third series on 3 November 2011 . It
entered production in early 2012 , and began airing 16 September 2012 on ITV and aired in the United States beginning 6 January 2013 . Series 3 No . overall No.
in series Title Directed by Written by Original air date UK viewers ( millions ) 17 `` Episode One '' Brian Percival Julian Fellowes 16 September 2012 ( 2012 -
09 - 16 ) 11.43 7.9 ( PBS ) March / April 1920 . Cora 's mother , Martha Levinson , sweeps into Downton for Matthew and Mary 's wedding , aggravating the
Dowager Countess ( among others ) with her critical and `` revolutionary '' American way of seeing things .
</item 12>

<item 13>
List of Downton Abbey episodes
Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 25 `` A Journey to the Highlands '' Andy Goddard Julian
Fellowes 25 December 2012 ( 2012 - 12 - 25 ) 10.28 August 1921 . The Crawley family heads north , to Duneagle Castle in Scotland , the ancestral home of the
MacClare family , to visit Lady Rose and her warring parents , Hugh ( `` Shrimpy '' ) and Susan , the Marquess and Marchioness of Flintshire . Bates , Anna ,
Molesley , and O'Brien also make the trip . Michael Gregson , the man who hired Lady Edith on at the newspaper , tells her that he is going to be in Scotland as
well . After Edith informs her family of this , Mary and Matthew disagree about Gregson 's motives . Gregson later declares his feelings for Edith and hopes to
find an ally in Matthew . Shrimpy tells Lord Grantham that he will have to sell his estate because he did not modernise it like Downton and now the money is all
gone .
</item 13>

<item 14>
List of Downton Abbey episodes
The Dowager Countess gets a feisty new lady 's maid , Denker , who falls out with pompous butler , Spratt ; Isobel enjoys the resulting spats . Cora and Robert
reconcile . At a point - to - point , Mary ( who got a daringly modern bob cut earlier in York ) encounters Gillingham and his ex-fiancée , Mabel Lane Fox , and
Charles Blake , whose plan to reunite Gillingham and Mabel seems to be working . After visiting Mrs Patmore 's cottage , Carson rather nervously asks Mrs Hughes
if she would be interested in investing in a property with him . Robert 's dog , Isis , appears to be unwell . 41 7 `` Episode Seven '' Philip John Julian
Fellowes 2 November 2014 ( 2014 - 11 - 02 ) 10.77 1924 : Rose introduces her new friend Atticus Aldridge and his parents , Lord and Lady Sinderby , to the
family .
</item 14>

<item 15>
List of Downton Abbey episodes
Michael Gregson is about to depart for Germany ; if he becomes a German citizen , he may be able to divorce his insane wife . Lady Rosamund discovers that Edith
spent the night with Gregson , and warns her about damaging her reputation . Lord Gillingham follows Mary back from London and proposes marriage . She refuses ,
saying she is still grieving Matthew 's death . 30 5 `` Episode Five '' Philip John Julian Fellowes 20 October 2013 ( 2013 - 10 - 20 ) 11.39 May 1922 . Alfred
applies to a chef training program at The Ritz , under Escoffier , but is turned down . Carson considers re-hiring Mr Molesley if Alfred leaves , but Molesley ,
unhappy at being demoted to a footman , dithers too long over the offer , and loses the opportunity . Thomas pressures Cora 's new lady 's maid , Baxter , to
spy on everyone for him . When a tenant farmer dies owing significant back rent , Mary and Tom want to end the lease and run the farm themselves .
</item 15>

<item 16>
List of Downton Abbey episodes
Anna is pregnant , so Mary plans to take her to the doctor in three months ' time . Thomas is interviewed by an eccentric widower , Sir Michael Reresby ( Ronald
Pickup ) for a position in decrepit Dryden Park , but he declines the offer . Violet 's butler , Spratt , is behaving strangely , which Denker notices . When
Sergeant Willis reveals that Spratt 's nephew has escaped from prison , Denker is certain that Spratt has helped him , and can now hold that over him . Daisy
hopes that Mr Mason can take over the Drewes ' farm . She mistakenly believes that Cora has already arranged it . Mr Carson and Mrs Hughes are married in the
church . During the wedding breakfast at the village school , Tom Branson and his daughter , Sybbie , unexpectedly arrive from Boston ; he announces he feels
Downton is his home and wants to stay . 47 `` Episode Four '' Philip John Julian Fellowes 11 October 2015 ( 2015 - 10 - 11 ) 10.39 May 1925 .
</item 16>

<item 17>
List of Downton Abbey episodes
Edith and Bertie are married on New Year 's Eve and leave to return to Brancaster Castle , where young Marigold is waiting with her step - grandmother . Dr
Clarkson informs Lord Merton that he has only a mild form of anaemia . During the reception , Anna suddenly goes into labour and gives birth to a healthy son .
Carson realizes his illness will ultimately prevent him from performing his duties , and tenders his resignation ; Robert reluctantly accepts , and suggests
that Thomas return as Butler ; Carson can retire with a pension , retaining an oversight role , which pleases all three . Violet accepts that Cora has taken
over her prime position within the family , and they reconcile . Notes ( edit ) Jump up ^ 10.245 million on ITV1 , 919,000 on ITV1 HD , and 601,000 on ITV1 + 1
. Jump up ^ 9.824 million on ITV1 , 978,000 on ITV1 HD , and 531,000 on ITV1 + 1 .
</item 17>

<item 18>
List of Downton Abbey episodes
Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 34 `` The London Season '' Jon East Julian Fellowes 25
December 2013 ( 2013 - 12 - 25 ) 9.4 August 1923 : The Granthams move to their London residence for Rose 's debutante ball and presentation at court , bringing
most servants . They are joined by Cora 's brother , Harold , and mother , Martha , from the United States . Lord Gillingham and Mr Blake attend , both still
courting Mary , and mutually antagonistic . Tom and Thomas initially remain at Downton . Tom unexpectedly meets with Sarah Bunting , who asks for a tour of
Downton Abbey . When they go to the upstairs gallery , Thomas sees them and later in London tells Lord Grantham about the incident , insinuating Tom took Sarah
to a bedroom . Tom later tells Lord Grantham the truth of the matter .
</item 18>

<item 19>
List of Downton Abbey episodes
27 `` Episode Two '' David Evans Julian Fellowes 29 September 2013 ( 2013 - 09 - 29 ) 12.10 March 1922 . A letter is found from Matthew , appointing Mary his
sole heir ; Lord Grantham is displeased by this , and prefers Mary be uninvolved in managing the estate -- he wants sole charge . Violet secretly supports Mary
, and urges her to learn the business from Tom . Discovering that Molesley has fallen on hard times , is working as a labourer , and has debts , Bates gets
money from the Dowager Countess , and pretends he is paying back Molesley for an earlier loan . Lady Rose and Anna attend a tea dance in York that is for the
servant class ; Rose dances with an under - gardener , but when another man tries to cut in , a fight ensues ; Rose and Anna quickly exit . Lord Grantham
announces that his solicitor has confirmed that Matthew 's letter is as good as a Will , and everyone urges him to include Mary in running the estate .
</item 19>

<item 20>
List of Downton Abbey episodes
After the party , Mary sees Rose and Jack kissing in the servants ' hall . Government inspectors arrive to inspect the estate : Mr Napier , an old friend of
Lady Mary , and Mr Blake , an acerbic liberal who politely clashes with her . 32 7 `` Episode Seven '' Ed Hall Julian Fellowes 3 November 2013 ( 2013 - 11 - 03
) 11.93 July 1922 . Robert leaves for America to bail Cora 's playboy brother out of trouble . Mary , told by Mrs Hughes about what happened to Anna , persuades
Robert to take Thomas with him as his valet instead of Bates , leaving Bates to support Anna . The Dowager Countess falls ill with bronchitis , and is nursed by
a selfless Isobel , who cheerfully ignores her patient 's snippy comments . Tom attends a council meeting to pursue his passion for politics , and meets a
chirpy young woman . Mary and Mr Blake inspect the newly arrived pigs ; finding them dehydrated and near death , they haul buckets of water together , getting
muddy and exhausted , though rather enjoying it .
</item 20>
=== END ITEM id=c7c04e5dcc57ce82 ===
