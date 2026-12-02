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

=== ITEM id=d0a22b78c83168af ===
Gold sentences and facts:
Sentence 0: A board of directors is a recognized group of people who jointly oversee the activities of an organization , which can be either a for - profit business , nonprofit organization , or a government agency . Such a board 's powers , duties , and responsibilities are determined by government regulations ( including the jurisdiction 's corporations law ) and the organization 's own constitution and bylaws . These authorities may specify the number of members of the board , how they are to be chosen , and how often they are to meet .
  Fact 0.0: A board of directors is a recognized group of people.
  Fact 0.1: A board of directors jointly oversees the activities of an organization.
  Fact 0.2: An organization overseen by a board of directors can be a for-profit business, a nonprofit organization, or a government agency.
  Fact 0.3: A board's powers, duties, and responsibilities are determined by government regulations, including the jurisdiction's corporations law.
  Fact 0.4: A board's powers, duties, and responsibilities are determined by the organization's own constitution and bylaws.
  Fact 0.5: The authorities over a board may specify the number of members of the board.
  Fact 0.6: The authorities over a board may specify how board members are chosen.
  Fact 0.7: The authorities over a board may specify how often the board is to meet.

Retrieved items:
<item 1>
Board of directors
Larger institutional investors also grant the board proxies . The large number of shareholders also makes it hard for them to organize . However , there have
been moves recently to try to increase shareholder activism among both institutional investors and individuals with small shareholdings . A contrasting view is
that in large public companies it is upper management and not boards that wield practical power , because boards delegate nearly all of their power to the top
executive employees , adopting their recommendations almost without fail . As a practical matter , executives even choose the directors , with shareholders
normally following management recommendations and voting for them . In most cases , serving on a board is not a career unto itself . For major corporations ,
the board members are usually professionals or leaders in their field . In the case of outside directors , they are often senior leaders of other organizations
. Nevertheless , board members often receive remunerations amounting to hundreds of thousands of dollars per year since they often sit on the boards of several
companies . Inside directors are usually not paid for sitting on a board , but the duty is instead considered part of their larger job description . Outside
directors are usually paid for their services .
</item 1>

<item 2>
Board of directors
This ensures a distinction between management by the executive board and governance by the supervisory board and allows for clear lines of authority . The aim
is to prevent a conflict of interest and too much power being concentrated in the hands of one person . There is a strong parallel here with the structure of
government , which tends to separate the political cabinet from the management civil service . In the United States , the board of directors ( elected by the
shareholders ) is often equivalent to the supervisory board , while the executive board may often be known as the executive committee ( operating committee or
executive council ) , composed of the CEO and their direct reports ( other C - level officers , division / subsidiary heads ) . History ( edit ) The meeting
room of the Heren XVII ( nl ) , the Dutch East India Company 's board of directors , in the Oost - Indisch Huis ( Amsterdam ) . The Dutch East India Company (
VOC ) is often considered by many to be an early pioneering model of the modern corporation . In 1610 , the company established its administrative center ( the
VOC 's second headquarters ) in Batavia with a Governor - General in charge , as the company 's de facto chief executive .
</item 2>

<item 3>
Board of directors
^ Jump up to : Robert 2011 , p. 481 - 483 . Jump up ^ McNamara , Carter . `` Overview of Roles and Responsibilities of Corporate Board of Directors '' . Free
Management Library . Authenticity Consulting , LLC . Retrieved 2008 - 01 - 26 . Jump up ^ `` Basic Role of the Board '' . Governance Basics . Institute on
Governance ( Canada ) . Archived from the original on 30 December 2007 . Retrieved 2008 - 01 - 27 . ^ Jump up to : Robert 2011 , p. 484 . Jump up ^ This section
was developed from numerous definitions in USLegal.com , BusinessDictionary.com , Dictionary.com , The Free Dictionary by Farlex ( `` inside director '' ; ``
executive director '' ; `` outside director '' ; `` nonexecutive director '' ) , Macmillan Dictionary , and Economics-dictionary.com . Jump up ^ `` Executive
Director '' . Investopedia . Retrieved 24 May 2013 . Jump up ^ `` Outside Director '' . Investopedia . Retrieved 24 May 2013 .
</item 3>

<item 4>
Board of directors
Some jurisdictions also permit the board of directors to appoint directors , either to fill a vacancy which arises on resignation or death , or as an addition
to the existing directors. ( needs citation ) In practice , it can be quite difficult to remove a director by a resolution in general meeting . In many legal
systems , the director has a right to receive special notice of any resolution to remove him or her ; the company must often supply a copy of the proposal to
the director , who is usually entitled to be heard by the meeting . The director may require the company to circulate any representations that he wishes to make
. Furthermore , the director 's contract of service will usually entitle him to compensation if he is removed , and may often include a generous `` golden
parachute '' which also acts as a deterrent to removal . A recent study examines how corporate shareholders voted in director elections in the United States .
It found that directors received fewer votes from shareholders when their companies performed poorly , had excess CEO compensation , or had poor shareholder
protection . Also , directors received fewer votes when they did not regularly attend board meetings or received negative recommendations from a proxy advisory
firm .
</item 4>

<item 5>
Board of directors
In most common law countries , the powers of the board are vested in the board as a whole , and not in the individual directors . However , in instances an
individual director may still bind the company by his acts by virtue of his ostensible authority ( see also : the rule in Turquand 's Case ) . Duties ( edit )
Main articles : Directors ' duties and Fiduciary duties Because directors exercise control and management over the organization , but organizations are ( in
theory ) run for the benefit of the shareholders , the law imposes strict duties on directors in relation to the exercise of their duties . The duties imposed
on directors are fiduciary duties , similar to those that the law imposes on those in similar positions of trust : agents and trustees . The duties apply to
each director separately , while the powers apply to the board jointly . Also , the duties are owed to the company itself , and not to any other entity . This
does not mean that directors can never stand in a fiduciary relationship to the individual shareholders ; they may well have such a duty in certain
circumstances . `` Proper purpose '' ( edit ) Directors must exercise their powers for a proper purpose .
</item 5>

<item 6>
Board of directors
The setup of a board of directors vary widely across organizations and may include provisions that are applicable to corporations , in which the `` shareholders
'' are the members of the organization . A difference may be that the membership elects the officers of the organization , such as the president and the
secretary , and the officers become members of the board in addition to the directors and retain those duties on the board . The directors may also be
classified as officers in this situation . There may also be ex-officio members of the board , or persons who are members due to another position that they hold
. These ex-officio members have all the same rights as the other board members . Members of the board may be removed before their term is complete . Details on
how they can be removed are usually provided in the bylaws . If the bylaws do not contain such details , the section on disciplinary procedures in Robert 's
Rules of Order may be used . Corporations ( edit ) In a publicly held company , directors are elected to represent and are legally obligated as fiduciaries to
represent owners of the company -- the shareholders / stockholders .
</item 6>

<item 7>
Board of directors
Inside director -- a director who , in addition to serving on the board , has a meaningful connection to the organization Outside director -- a director who ,
other than serving on the board , has no meaningful connections to the organization Executive director -- an inside director who is also an executive with the
organization . The term is also used , in a completely different sense , to refer to a CEO Non-executive director -- an inside director who is not an executive
with the organization Shadow or de facto director -- an individual who is not a named director but who nevertheless directs or controls the organization Nominee
director -- an individual who is appointed by a shareholder , creditor or interest group ( whether contractually or by resolution at a company meeting ) and who
has a continuing loyalty to the appointor / s or other interest in the appointing company Individual directors often serve on more than one board . This
practice results in an interlocking directorate , where a relatively small number of individuals have significant influence over a large number of important
entities . This situation can have important corporate , social , economic , and legal consequences , and has been the subject of significant research .
</item 7>

<item 8>
Board of directors
This percentage has increased in recent years . Criticism ( edit ) According to John Gillespie , a former investment banker and co-author of a book critical of
boards , `` Far too much of their time has been for check - the - box and cover - your - behind activities rather than real monitoring of executives and
providing strategic advice on behalf of shareholders '' . At the same time , scholars have found that individual directors have a large effect on major
corporate initiatives such as mergers and acquisitions and cross-border investments . The issue of gender representation on corporate boards of directors has
been the subject of much criticism in recent years . Governments and corporations have responded with measures such as legislation mandating gender quotas and
comply or explain systems to address the disproportionality of gender representation on corporate boards . A study of the French corporate elite has found that
certain social classes are also disproportionately represented on boards , with those from the upper and , especially , upper - middle classes tending to
dominate .
</item 8>

<item 9>
Board of directors
Law360 . Jump up ^ See for example Barber 's Case ( 1877 ) 5 Ch D 963 and Re Portuguese Consolidated Copper Mines ( 1889 ) 42 Ch D 160 Jump up ^ Breckland Group
Holdings Ltd v London and Suffolk Properties ( 1989 ) BCLC 100 Jump up ^ Percival v Wright ( 1902 ) Ch 421 Jump up ^ For example , if the board is authorised by
the shareholders to negotiate with a takeover bidder .
</item 9>

<item 10>
Board of directors
Typical inside directors are : A chief executive officer ( CEO ) who may also be chairman of the board Other executives of the organization , such as its chief
financial officer ( CFO ) or executive vice president Large shareholders ( who may or may not also be employees or officers ) Representatives of other
stakeholders such as labor unions , major lenders , or members of the community in which the organization is located An inside director who is employed as a
manager or executive of the organization is sometimes referred to as an executive director ( not to be confused with the title executive director sometimes used
for the CEO position in some organizations ) . Executive directors often have a specified area of responsibility in the organization , such as finance ,
marketing , human resources , or production . Outside director ( edit ) Main article : Independent director An outside director is a member of the board who is
not otherwise employed by or engaged with the organization , and does not represent any of its stakeholders . A typical example is a director who is president
of a firm in a different industry . Outside directors are not employees of the company or affiliated with it in any other way . Outside directors bring outside
experience and perspectives to the board .
</item 10>

<item 11>
Board of directors
( eds ) , Comparative Corporate Governance : The State of the Art and Emerging Research ( Clarendon 1998 ) KJ Hopt and PC Leyens , ' Board Models in Europe --
Recent Developments of Internal Corporate Governance Structures in Germany , the United Kingdom , France , and Italy ' ( 2004 ) EGCI Working Paper Robert ,
Henry M. ; et al. ( 2011 ) . Robert 's Rules of Order Newly Revised ( 11th ed . ) . Philadelphia , PA : Da Capo Press . ISBN 978 - 0 - 306 - 82020 - 5 .
Archived from the original on 26 July 2017 . External links ( edit ) Web site of the Board of a large U.S. university , illustrating a typical board 's
composition , duties , concerns , etc . Guidance on director 's duties ( Lemon & Co ) National Association of Corporate Directors European Directors and Board
Members Association Corporate Governance Board Leadership Training , Global Corporate Governance Forum BoardofDirectors.com.
</item 11>

<item 12>
Board of directors
According to Investopedia , some analysts think the ideal size is seven . State law may specify a minimum number of directors , maximum number of directors ,
and qualifications for directors ( e.g. whether board members must be individuals or may be business entities ) . Committees ( edit ) While a board may have
several committees , two -- the compensation committee and audit committee -- are critical and must be made up of at least three independent directors and no
inside directors . Other common committees in boards are nominating and governance . Compensation ( edit ) Directors of Fortune 500 companies received median
pay of $234,000 in 2011 . Directorship is a part - time job . A recent National Association of Corporate Directors study found directors averaging just 4.3
hours a week on board work . Surveys indicate that about 20 % of nonprofit foundations pay their board members , and 2 % of American nonprofit organizations do
. 80 % of nonprofit organizations require board members to personally contribute to the organization , as BoardSource recommends . This percentage has increased
in recent years .
</item 12>

<item 13>
Board of directors
However , in membership organizations , the members elect the president of the organization and the president becomes the chair of the board , unless the bylaws
say otherwise . Directors ( edit ) The directors of an organization are the persons who are members of its board . Several specific terms categorize directors
by the presence or absence of their other relationships to the organization . Inside director ( edit ) An inside director is a director who is also an employee
, officer , chief executive , major shareholder , or someone similarly connected to the organization . Inside directors represent the interests of the entity 's
stakeholders , and often have special knowledge of its inner workings , its financial or market position , and so on .
</item 13>

<item 14>
Board of directors
crisis Sales Security Service Strategic Supply chain Systems administrator Talent Technology Organization ( show ) Architecture Behavior Communication Culture
Conflict Development Engineering Hierarchy Patterns Space Structure Trade ( show ) Business analysis Business ethics Business plan Business judgment rule
Consumer behaviour Business operations International business Business model International trade Business process Business statistics Business and economics
portal Typical duties of boards of directors include : governing the organization by establishing broad policies and setting out strategic objectives ;
selecting , appointing , supporting and reviewing the performance of the chief executive ( of which the titles vary from organization to organization ; the
chief executive may be titled chief executive officer , president or executive director ) ; terminating the chief executive ; ensuring the availability of
adequate financial resources ; approving annual budgets ; accounting to the stakeholders for the organization 's performance ; setting the salaries ,
compensation and benefits of senior management ; The legal responsibilities of boards and board members vary with the nature of the organization , and between
jurisdictions . For companies with publicly trading stock , these responsibilities are typically much more rigorous and complex than for those of other types .
Typically , the board chooses one of its members to be the chairman ( more usually now called the `` chair '' or `` chairperson '' ) , who holds whatever title
is specified in the bylaws or articles of association .
</item 14>

<item 15>
Board of directors
Outside directors are usually paid for their services . These remunerations vary between corporations , but usually consist of a yearly or monthly salary ,
additional compensation for each meeting attended , stock options , and various other benefits . such as travel , hotel and meal expenses for the board meetings
. Tiffany & Co. , for example , pays directors an annual retainer of $46,500 , an additional annual retainer of $2,500 if the director is also a chairperson of
a committee , a per - meeting - attended fee of $2,000 for meetings attended in person , a $500 fee for each meeting attended via telephone , in addition to
stock options and retirement benefits . Two - tier system ( edit ) In some European and Asian countries , there are two separate boards , an executive board for
day - to - day business and a supervisory board ( elected by the shareholders and employees ) for supervising the executive board . In these countries , the CEO
( chief executive or managing director ) presides over the executive board and the chairman presides over the supervisory board , and these two roles will
always be held by different people .
</item 15>

<item 16>
Board of directors
Process and structure ( edit ) The process for running a board , sometimes called the board process , includes the selection of board members , the setting of
clear board objectives , the dissemination of documents or board package to the board members , the collaborative creation of an agenda for the meeting , the
creation and follow - up of assigned action items , and the assessment of the board process through standardized assessments of board members , owners , and
CEOs . The science of this process has been slow to develop due to the secretive nature of the way most companies run their boards , however some
standardization is beginning to develop . Some who are pushing for this standardization in the USA are the National Association of Corporate Directors ,
McKinsey Consulting and The Board Group . Board meetings ( edit ) A board of directors conducts its meetings according to the rules and procedures contained in
its governing documents . These procedures may allow the board to conduct its business by conference call or other electronic means . They may also specify how
a quorum is to be determined . Most organizations have adopted Robert 's Rules of Order as its guide to supplement its own rules .
</item 16>

<item 17>
Board of directors
Board of directors - wikipedia Board of directors Jump to : navigation , search `` Board Room '' and `` Board of Trustees '' redirect here . For other uses ,
see Board Room ( disambiguation ) and Board of Trustees ( disambiguation ) . A meeting of a board of directors of the Leipzig -- Dresden Railway Company in 1852
A board of directors is a recognized group of people who jointly oversee the activities of an organization , which can be either a for - profit business ,
nonprofit organization , or a government agency . Such a board 's powers , duties , and responsibilities are determined by government regulations ( including
the jurisdiction 's corporations law ) and the organization 's own constitution and bylaws . These authorities may specify the number of members of the board ,
how they are to be chosen , and how often they are to meet . In an organization with voting members , the board is accountable to , and might be subordinate to
, the organization 's full membership , which usually vote for the members of the board . In a stock corporation , non-executive directors are voted for by the
shareholders and the board is the highest authority in the management of the corporation .
</item 17>

<item 18>
Board of directors
See also ( edit ) Alternate director Celebrity board director Chairman Chief executive officer Corporate governance Corporate title Gender representation on
corporate boards of directors Interlocking directorate Governing boards of colleges and universities in the United States Managing director Non-executive
director Parliamentary procedure in the corporate world President ( corporate title ) Supervisory board ( in German : `` Aufsichtsrat '' ) Trustee Vorstand ,
German for `` management board '' Notes ( edit ) Jump up ^ For example , in the United Kingdom , see section 303 of the Companies Act 1985 . Jump up ^ In the
United Kingdom it is 28 days ' notice , see sections 303 ( 2 ) and 379 of the Companies Act 1985 . Jump up ^ In the United Kingdom , see section 304 ( 1 ) of
the Companies Act 1985 . A private company can not use a written resolution under section 381A -- a meeting must be held . Jump up ^ In the United Kingdom , see
sections 303 ( 2 ) and ( 3 ) of the Companies Act 1985 .
</item 18>

<item 19>
Board of directors
Most organizations have adopted Robert 's Rules of Order as its guide to supplement its own rules . In this book , the rules for conducting board meetings may
be less formal if there is no more than about a dozen board members present . An example of the informality is that motions are not required if it 's clear what
is being discussed . Size ( edit ) Historically , nonprofit boards have not uncommonly had large boards with up to twenty - four members , but a modern trend is
to have smaller boards as small as six or seven people . Studies suggest that after seven people , each additional person reduces the effectiveness of group -
decision - making . Non-corporate boards ( edit ) The role and responsibilities of a board of directors vary depending on the nature and type of business entity
and the laws applying to the entity ( see types of business entity ) . For example , the nature of the business entity may be one that is traded on a public
market ( public company ) , not traded on a public market ( a private , limited or closely held company ) , owned by family members ( a family business ) , or
exempt from income taxes ( a non-profit , not for profit , or tax - exempt entity ) .
</item 19>

<item 20>
Board of directors
The changes have therefore been the subject of some criticism . United States ( edit ) Sarbanes -- Oxley Act ( edit ) The Sarbanes -- Oxley Act of 2002 has
introduced new standards of accountability on boards of U.S. companies or companies listed on U.S. stock exchanges . Under the Act , directors risk large fines
and prison sentences in the case of accounting crimes . Internal control is now the direct responsibility of directors . The vast majority of companies covered
by the Act have hired internal auditors to ensure that the company adheres to required standards of internal control . The internal auditors are required by law
to report directly to an audit board , consisting of directors more than half of whom are outside directors , one of whom is a `` financial expert . '' The law
requires companies listed on the major stock exchanges ( NYSE , NASDAQ ) to have a majority of independent directors -- directors who are not otherwise employed
by the firm or in a business relationship with it . Size ( edit ) According to the Corporate Library 's study , the average size of publicly traded company 's
board is 9.2 members , and most boards range from 3 to 31 members .
</item 20>
=== END ITEM id=d0a22b78c83168af ===

=== ITEM id=957bf2a29665d578 ===
Gold sentences and facts:
Sentence 0: Pagliacci (] ; literal translation, "Clowns") is an Italian opera in a prologue and two acts, with music and libretto by Ruggero Leoncavallo.
  Fact 0.0: Pagliacci is an Italian opera.
  Fact 0.1: Pagliacci has a prologue and two acts.
  Fact 0.2: Pagliacci has music and libretto by Ruggero Leoncavallo.
  Fact 0.3: The literal translation of Pagliacci is 'Clowns'.
Sentence 1: Suor Angelica (Sister Angelica) is an opera in one act by Giacomo Puccini to an original Italian libretto by Giovacchino Forzano.
  Fact 1.0: Suor Angelica (Sister Angelica) is an opera.
  Fact 1.1: Suor Angelica is in one act.
  Fact 1.2: Suor Angelica is by Giacomo Puccini.
  Fact 1.3: Suor Angelica has an original Italian libretto by Giovacchino Forzano.

Retrieved items:
<item 1>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 1>

<item 2>
Anna Aglatova
There, in 2006, she sang the role of "Susanna" at the "The Marriage of Figaro" which was performed at the Moscow International Performance Arts Center and was
directed by Tatjana Guerbaca while Teodor Currentzis was its conductor.

 In 2008 she became an All-Russian Festival winner, and next year became "Triumph prize" recipient.
</item 2>

<item 3>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 3>

<item 4>
Anna Nechaeva
Anna Nechaeva is Russian soprano singer who was born in Saratov and used attend its Conservatory in 1996.

 Later she was offered to perform the role of "Tatiana" in "Eugene Onegin" at the Saint Petersburg Conservatory and by 2003 became a soloist at the Saint
Petersburg Opera where she continued her original role as well as other title roles in Giacomo Puccini's "Gianni Schicchi", Madama Butterfly, and "Suor
Angelica".

 From 2008 to 2011 she became a soloist at the Mikhaylovsky Theatre where she performed roles of "Nedda" in "Pagliacci" and "Rachel" in "The Jews" as well as
the title roles of "Rusalka" and of course "Tatiana" in "Eugene Onegin".

 In 2012, she made her first public appearance with Bolshoi Theatre where she sang in "The Enchantress" portraying "Nastasya" becoming soloist there the same
year.
</item 4>

<item 5>
Barbara Frittoli
Barbara Frittoli (born 19 April 1967) is an Italian operatic soprano who has sung leading roles in opera houses throughout Europe and in the United States.

 She was born in Milan and graduated from the Milan Conservatory.

 She made her Metropolitan Opera debut in 1995 as Micaela in "Carmen" and has gone on to sing in over 80 performances there including Donna Elvira in "Don
Giovanni", Fiordiligi in "Così fan tutte", Angelica in "Suor Angelica", Desdemona in "Otello", the title role in "Luisa Miller", Amelia in "Simon Boccanegra",
Vitellia in "La clemenza di Tito" and Alicia Ford in "Falstaff".
</item 5>

<item 6>
Suor Angelica
Suor Angelica (Sister Angelica) is an opera in one act by Giacomo Puccini to an original Italian libretto by Giovacchino Forzano.

 It is the second opera of the trio of operas known as "Il trittico" ("Triptych").

 It received its world premiere at the Metropolitan Opera on December 14, 1918.
</item 6>

<item 7>
The Consul
The Consul is an opera in three acts with music and libretto by Gian Carlo Menotti, his first full-length opera.
</item 7>

<item 8>
The Carp (opera)
The Carp is a one-act comic opera (styled "a whimsicality") with a libretto by Frank Desprez and music by Alfred Cellier.

 It was first produced at the Savoy Theatre from 13 February 1886 to 19 January 1887, as a companion piece to "The Mikado".

 It was then revived as companion to "Ruddigore" from 21 February 1887 to 5 November 1887.

 The piece also toured throughout 1888.
</item 8>

<item 9>
Marie-Josée Lord
Marie-Josée Lord is a Haitian-born Canadian soprano.

 Lord was adopted from Haiti at the age of six and grew up in Lévis.

 She made her professional debut as Liù in Turandot in 2003 at the Opéra de Québec.

 She was particularly noted for her Suor Angelica in 2006.

 Her debut album of arias was released in 2011, becoming one of the Canadian label Atma's best-selling recordings.
</item 9>

<item 10>
Agrippina (opera)
Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.

 Composed for the 1709–10 Venice "Carnevale" season, the opera tells the story of Agrippina, the mother of Nero, as she plots the downfall of the Roman Emperor
Claudius and the installation of her son as emperor.

 Grimani's libretto, considered one of the best that Handel set, is an "anti-heroic satirical comedy", full of topical political allusions.

 Some analysts believe that it reflects Grimani's political and diplomatic rivalry with Pope Clement XI.
</item 10>

<item 11>
The material surveys Italian opera history and related figures. Verdi’s Busseto theatre opened in 1868, seats 300, and occupies the former Pallavicino fortress.
Verdi studied under Ferdinando Provesi from age 11; French composer Ambroise Thomas wrote *Mignon* and *Hamlet*, whose 1868 premiere featured bass Armand
Castelmary, later famed for dying onstage in New York. Monteverdi, a Renaissance-to-Baroque pioneer,
</item 11>

<item 12>
Giovacchino Forzano
Giovacchino Forzano (] ; 19 November 1884 – 28 October 1970) was an Italian playwright, librettist, stage director, and film director.

 A resourceful writer, he authored numerous popular plays and produced opera librettos for most of the major Italian composers of the early twentieth century,
including the librettos for Giacomo Puccini's "Suor Angelica" and "Gianni Schicchi".
</item 12>

<item 13>
Bernhard Bötel’s roles ranged from Mozart’s Belmonte to Verdi’s Duke of Mantua. The entries survey operas across eras: Gluck’s reform works *Orfeo ed Euridice*
(1762) and *Paride ed Elena* (1770); Hasse’s *Romolo ed Ersilia* (1765); Rossini’s *Mosè in Egitto* (1818); and later works by Donizetti, Bernstein,
</item 13>

<item 14>
Il trittico
Il trittico ("The Triptych") is the title of a collection of three one-act operas, "Il tabarro", "Suor Angelica", and "Gianni Schicchi", by Giacomo Puccini.

 The work received its world premiere at the Metropolitan Opera on 14 December 1918.
</item 14>

<item 15>
Lucrezia Borgia (opera)
Lucrezia Borgia is a melodramatic opera in a prologue and two acts by Gaetano Donizetti.

 Felice Romani wrote the Italian libretto after the play "Lucrezia Borgia" by Victor Hugo, in its turn after the legend of Lucrezia Borgia.

 "Lucrezia Borgia" was first performed on 26 December 1833 at La Scala, Milan.
</item 15>

<item 16>
Rita Fornia
Rita Fornia (17 July 1878 – 27 October 1922) was an American opera singer.

 She began her career in Europe at the beginning of the 20th century singing coloratura soprano roles.

 Early on in her career her voice darkened and dropped slightly causing her to focus more within the mezzo-soprano repertoire while still singing some soprano
roles.

 She joined the Metropolitan Opera company in 1907 where she performed regularly in mostly supporting roles until her retirement in 1922.

 She is best remembered today for portraying the role of the Abbess in the original production of Puccini's "Suor Angelica" in 1918.
</item 16>

<item 17>
Pagliacci
Pagliacci (] ; literal translation, "Clowns") is an Italian opera in a prologue and two acts, with music and libretto by Ruggero Leoncavallo.

 It is the only Leoncavallo opera that is still widely performed.

 Opera companies have frequently staged "Pagliacci" with "Cavalleria rusticana" by Mascagni, a double bill known colloquially as 'Cav and Pag'.
</item 17>

<item 18>
The entries span opera, music, theatre, literature and Renaissance history. Bernhard Bötel sang roles from Mozart to Verdi; operas range from Gluck and Hasse to
Rossini and later composers. Commedia dell’arte’s masked stock characters, improvisation and lazzi are described. Musical highlights include Tchaikovsky’s
Second Piano Concerto, Debussy’s *Masques* and Bartók’s quartets. Other topics include Verdi’s Busseto theatre,
</item 18>

<item 19>
Operalia, The World Opera Competition
Operalia, The World Opera Competition is an annual international competition for young opera singers.

 Founded in 1993 by Plácido Domingo, the competition has helped launch the careers of several important artists, such as Joseph Calleja, Giuseppe Filianoti,
Rolando Villazón, José Cura, Joyce DiDonato, Elizabeth Futral, Inva Mula, Ana María Martínez and Sonya Yoncheva.
</item 19>

<item 20>
Stiffelio
Stiffelio is an opera in three acts by Giuseppe Verdi, from an Italian libretto by Francesco Maria Piave.

 The origin of this was the novel “Le pasteur d’hommes”, by Émile Souvestre, which was published in 1838.

 This was adapted into the French play "Le pasteur, ou L'évangile et le foyer" by Émile Souvestre and Eugène Bourgeois.

 That was in turn translated into Italian by Gaetano Vestri as "Stifellius"; this formed the basis of Piave's libretto.
</item 20>
=== END ITEM id=957bf2a29665d578 ===

=== ITEM id=4d7c7c0b88bdfbe5 ===
Gold sentences and facts:
Sentence 0: When Hoyt Axton performed the song to the group , two of the three main vocalists -- Danny Hutton and Cory Wells -- rejected the song , but Chuck Negron felt that the band needed a `` silly song '' to help bring the band back together as a working unit . Negron also felt that the song `` was n't even close to our best record , but it might have been one of our most honest . ''
  Fact 0.0: Hoyt Axton performed the song to the group.
  Fact 0.1: Two of the three main vocalists, Danny Hutton and Cory Wells, rejected the song.
  Fact 0.2: Chuck Negron felt that the band needed a 'silly song' to help bring the band back together as a working unit.
  Fact 0.3: Chuck Negron also felt that the song was not even close to the band's best record.
  Fact 0.4: Chuck Negron also felt that the song might have been one of the band's most honest.
Sentence 1: The song , which has been described by members of Three Dog Night as a `` kid 's song '' and a `` silly song '' , topped the main singles charts in North America , was certified gold by the RIAA , and has since been covered by multiple artists .
  Fact 1.0: Members of Three Dog Night have described the song as a 'kid's song'.
  Fact 1.1: Members of Three Dog Night have described the song as a 'silly song'.
  Fact 1.2: The song topped the main singles charts in North America.
  Fact 1.3: The song was certified gold by the RIAA.
  Fact 1.4: The song has since been covered by multiple artists.

Retrieved items:
<item 1>
Joy to the World (Three Dog Night song)
Recording Industry Association of America . Retrieved April 8 , 2013 . If necessary , click Advanced , then click Format , then select Single , then click
SEARCH Jump up ^ `` Highlights of ABC / Dunhill Convention '' . Billboard. 83 ( 34 ) : 50 . August 21 , 1971 . Retrieved April 6 , 2011 . Jump up ^ Sippel ,
John , ed . ( March 18 , 1972 ) . `` NARM Award Winners '' . Billboard. 84 ( 12 ) : 12 . Retrieved April 6 , 2011 . Jump up ^ `` Year End Charts - Year - end
Singles - The Billboard Hot 100 '' . Billboard.com . Archived from the original on 2007 - 11 - 03 . Retrieved 2009 - 08 - 29 . Jump up ^ Murrells , Joseph (
1978 ) . The Book of Golden Discs ( 2 , illustrated ed . ) . Barrie & Jenkins .
</item 1>

<item 2>
Joy to the World (Three Dog Night song)
Entertainment section . August 20 , 2008 . ISSN 1053 - 2889 . Retrieved April 5 , 2011 . Jump up ^ `` Jackson v. Axton '' . Law.justia.com . Retrieved 2016 - 10
- 04 . Jump up ^ `` Forum - 1970 ( ARIA Charts : Special Occasion Charts ) '' . Australian-charts.com . Archived from the original on 2016 - 10 - 20 . Retrieved
2017 - 05 - 07 . Jump up ^ `` 100 Singles '' ( PHP ) . RPM. 15 ( 15 ) . May 29 , 1971 . Retrieved April 5 , 2011 . Jump up ^ `` Musicline.de -- Three Dog Night
Single - Chartverfolgung '' ( in German ) . Media Control Charts . PhonoNet GmbH . Jump up ^ `` Dutchcharts.nl -- Three Dog Night -- Joy To The World '' ( in
Dutch ) . Single Top 100 .
</item 2>

<item 3>
Joy to the World (Three Dog Night song)
Axton wanted to persuade his record producers to record a new melody he had written and the producers asked him to sing any words to the tune . A member of
Three Dog Night said that the original lyrics to the song were `` Jeremiah was a prophet '' but `` no one liked that '' . When Hoyt Axton performed the song to
the group , two of the three main vocalists -- Danny Hutton and Cory Wells -- rejected the song , but Chuck Negron felt that the band needed a `` silly song ''
to help bring the band back together as a working unit . Negron also felt that the song `` was n't even close to our best record , but it might have been one of
our most honest . '' The song was recorded by Three Dog Night at American Recording Company , produced by Richard Podolor , and engineered by Bill Cooper .
Unlike most Three Dog Night songs recorded at that point , instead of having just the three main vocalists singing harmony , the song was recorded with all
seven members of the band singing . Drummer Floyd Sneed sings the deep lyric `` I wan na tell you '' towards the end of the song .
</item 3>

<item 4>
Joy to the World (Three Dog Night song)
It appears in 2017 and 2018 TV commercials for Big Lots . Preceded by `` Just My Imagination ( Running Away with Me ) '' by The Temptations Billboard Hot 100
number - one single April 17 , 1971 ( six weeks ) Succeeded by `` Brown Sugar '' by The Rolling Stones References ( edit ) ^ Jump up to : Celebrate : The Three
Dog Night Story , 1965 -- 1975 ( CD liner ) . Three Dog Night . United States : MCA Records . 1993 . pp. 27 , 30 , 31 . MCAD2 - 10956 . ^ Jump up to : Leaf ,
David ( 1993 ) . Celebrate : The Three Dog Night Story , 1965 -- 1975 ( CD liner ) . Three Dog Night . United States : MCA Records . p. 20 . MCAD2 - 10956 .
Jump up ^ `` Three Dog Night Headlines the Fair Tonight '' . Bainbridge Island Review . Entertainment section . August 20 , 2008 .
</item 4>

<item 5>
Joy to the World (Three Dog Night song)
In the suit Jackson claimed that Axton regularly credited him with co-authorship . Charts and awards ( edit ) Weekly charts ( 1971 ) Peak position Australia KMR
8 Canadian Top Singles Germany ( Official German Charts ) 17 Netherlands ( Single Top 100 ) 25 New Zealand ( Listener ) 12 UK Singles ( Official Charts Company
) 24 US Billboard Hot 100 Year - end charts ( 1971 ) Rank Australia 50 Canadian Top Singles US Billboard Hot 100 The single had been out less than two months ,
when on April 9 , 1971 , `` Joy to the World '' was certified gold by the Recording Industry Association of America , for shipments of over 1,000,000 units
across the United States . The record was also given a Gold Leaf award by RPM magazine for sales of over a million units . The record won the award for the Best
Selling Hit Single Record by the National Association of Recording Merchandisers in March 1972 . It was also ranked by Billboard magazine as the year - end # 1
pop single of 1971 .
</item 5>

<item 6>
Joy to the World (Three Dog Night song)
1965 -- 1975 ( 1993 ) 20th Century Masters -- The Millennium Collection : The Best of Three Dog Night ( 1999 ) Singles `` Nobody '' `` Try a Little Tenderness
'' `` One '' `` Easy to Be Hard '' `` Eli 's Coming '' `` Celebrate '' `` Mama Told Me ( Not to Come ) '' `` Out in the Country '' `` One Man Band '' `` Joy to
the World '' `` Liar '' `` An Old Fashioned Love Song '' `` Never Been to Spain '' `` The Family of Man '' `` Black & White '' `` Pieces of April '' `` Shambala
'' `` Let Me Serenade You '' `` The Show Must Go On '' `` Sure As I 'm Sittin ' Here '' `` Play Something Sweet ( Brickyard Blues ) '' `` Til the World Ends ''
`` Everybody Is a Masterpiece '' `` It 's a Jungle Out There '' Discography Book Billboard Year - End number one singles ( 1960 -- 1979 ) 1960 : `` Theme from A
Summer Place '' -- Percy Faith 1961 : `` Tossin ' and Turnin ' '' -- Bobby Lewis 1962 : ``
</item 6>

<item 7>
Joy to the World (Three Dog Night song)
. Barrie & Jenkins . ISBN 0 - 214 - 20480 - 4 . Jump up ^ https://www.lambiek.net/artists/j/johnston_daniel.htm Jump up ^
https://www.lambiek.net/artists/j/johnston_daniel.htm Jump up ^ `` Big Lots TV Commercial , ' Joy : Recliners ' Song by Three Dog Night '' . ispot.tv .
Retrieved December 24 , 2017 .
</item 7>

<item 8>
Joy to the World (Three Dog Night song)
The song , which has been described by members of Three Dog Night as a `` kid 's song '' and a `` silly song '' , topped the main singles charts in North
America , was certified gold by the RIAA , and has since been covered by multiple artists . The song is featured prominently in the film The Big Chill . It is
sung by a child character at the beginning and the Three Dog Night recording is played over the end credits . It is also played at the end of every Denver
Broncos home victory . Notable playings of this song after Broncos victories included then - Chicago Bears head coach Abe Gibron 's singing along with the song
in 1973 ; and at the end of Super Bowl XXXII , played at Qualcomm Stadium in San Diego . It was also played at the end of Super Bowl XXXIII at Pro Player ( now
Hard Rock ) Stadium in Miami Gardens , Florida and Super Bowl 50 in Santa Clara , California . Contents ( hide ) 1 Background and recording 2 Charts and awards
3 In popular culture 4 References 5 External links Background and Recording ( edit ) Some of the words are nonsensical .
</item 8>

<item 9>
Joy to the World (Three Dog Night song)
Genre Rock Length 3 : 50 ( album ) 3 : 17 ( single ) Label Dunhill Songwriter ( s ) Hoyt Axton Producer ( s ) Richard Podolor Three Dog Night singles chronology
`` One Man Band '' ( 1970 ) `` Joy to the World '' ( 1971 ) `` Liar '' ( 1971 ) `` One Man Band '' ( 1970 ) `` Joy to the World '' ( 1971 ) `` Liar '' ( 1971 )
`` Joy to the World '' is a song written by Hoyt Axton , and made famous by the band Three Dog Night . The song is also popularly known by its opening lyric ,
`` Jeremiah was a bullfrog '' . Three Dog Night originally released the song on their fourth studio album , Naturally in November 1970 and subsequently released
an edited version of the song as a single in February 1971 .
</item 9>

<item 10>
Joy to the World (Three Dog Night song)
Single Top 100 . Jump up ^ Flavour of New Zealand , 31 May 1971 Jump up ^ `` Official Singles Chart Top 100 '' . Official Charts Company . Jump up ^ `` Three
Dog Night Chart History ( Hot 100 ) '' . Billboard . Jump up ^ `` Forum - 1970 ( ARIA Charts : Special Occasion Charts ) '' . Australian-charts.com . Archived
from the original on 2016 - 10 - 20 . Retrieved 2017 - 05 - 07 . Jump up ^ `` 100 Top Singles of ' 71 '' ( PHP ) . RPM. 16 ( 20 ) : 5 . January 8 , 1972 .
Retrieved April 5 , 2011 . Jump up ^ `` Top 100 Hits of 1971 / Top 100 Songs of 1971 '' . Musicoutfitters.com . Retrieved 2016 - 10 - 04 . Jump up ^ `` American
single certifications -- Three Dog Night -- Joy to the World '' . Recording Industry Association of America .
</item 10>

<item 11>
What a Friend We Have in Jesus
In some settings , the lyrics have been matched to other tunes such as the Welsh `` Calon Lân '' ( originally wedded to the Welsh poem translated as `` A Pure
Heart '' ) . What a Friend We Have In Jesus Performed by the Onward Brass Band Problems playing this file ? See media help . Contents ( hide ) 1 Renditions 1.1
In Asia 2 In popular culture 3 Published versions 4 References 5 External links Renditions ( edit ) Washington Phillips , as `` Jesus Is My Friend '' ( 1928 ,
Columbia Records ) Bing Crosby ( 1951 , Beloved Hymns ) Rosemary Clooney ( 1959 , Hymns from the Heart , MGM Records ) Ella Fitzgerald with the Ralph Carmichael
Choir ( 1967 , Brighten the Corner ) Aretha Franklin ( 1972 , Amazing Grace ) Alan Price used the tune for his song `` Changes '' in the 1973 film O Lucky Man !
, which was reused in a Volkswagen commercial of the same name with Paula Hamilton in the 1980s .
</item 11>

<item 12>
Joy to the World (Three Dog Night song)
ispot.tv . Retrieved December 24 , 2017 . External links ( edit ) Lyrics of this song at MetroLyrics Three Dog Night Danny Hutton Michael Allsup Paul Kingery
Pat Bautz Eddie Reasoner David Morgan Cory Wells Chuck Negron Jimmy Greenspoon Floyd Sneed Joe Schermie Skip Konte Al Ciner Gary Moon Richard Campbell Studio
albums Three Dog Night ( 1968 ) Suitable for Framing ( 1969 ) It Ai n't Easy ( 1970 ) Naturally ( 1970 ) Harmony ( 1971 ) Seven Separate Fools ( 1972 ) Cyan (
1973 ) Hard Labor ( 1974 ) Coming Down Your Way ( 1975 ) American Pastime ( 1976 ) It 's a Jungle ( 1983 ) Live albums Captured Live at the Forum ( 1969 )
Around the World with Three Dog Night ( 1973 ) Compilations Golden Bisquits ( 1971 ) Joy to the World : Their Greatest Hits ( 1975 ) The Best of 3 Dog Night (
1982 ) Celebrate : The Three Dog Night Story , 1965 -- 1975 (
</item 12>

<item 13>
Joy to the World (Three Dog Night song)
The single went on to sell 5 million copies worldwide , making it one of the best - selling singles of all time . In popular culture ( edit ) Singer -
songwriter Daniel Johnston likes this song , which inspired his own character Jeremiah the bullfrog , whom he often draws in his artwork and advertisements .
The frog is also featured on the cover of his album Hi , How Are You ( 1983 ) and has become an official music mascot for Johnston . It is sung by the son of
one of the main characters at the start of the film The Big Chill ( 1983 ) and is featured on the soundtrack . In The X-Files TV series ( Detour - S05E04 ) ,
Scully sings this song while she 's lost in a forest with Mulder to show him she is awake and he can rest . It is played during the end credits of the R - rated
animated film , Sausage Party ( 2016 ) , and later in the end credits of the PG - 13 - rated animated film A Very Spooky Night . It appears in 2017 and 2018 TV
commercials for Big Lots .
</item 13>

<item 14>
Joy to the World (Three Dog Night song)
Sugar '' -- The Archies 1970 : `` Bridge over Troubled Water '' -- Simon & Garfunkel 1971 : `` Joy to the World '' -- Three Dog Night 1972 : `` The First Time
Ever I Saw Your Face '' -- Roberta Flack 1973 : `` Tie a Yellow Ribbon Round the Ole Oak Tree '' -- Tony Orlando and Dawn 1974 : `` The Way We Were '' -- Barbra
Streisand 1975 : `` Love Will Keep Us Together '' -- Captain & Tennille 1976 : `` Silly Love Songs '' -- Wings 1977 : `` Tonight 's the Night ( Gonna Be Alright
) '' -- Rod Stewart 1978 : `` Shadow Dancing '' -- Andy Gibb 1979 : `` My Sharona '' -- The Knack Complete list ( 1946 -- 1959 ) ( 1960 -- 1979 ) ( 1980 -- 1999
) ( 2000 -- 2019 ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 14>

<item 15>
Joy to the World (Three Dog Night song)
: `` Tossin ' and Turnin ' '' -- Bobby Lewis 1962 : `` Stranger on the Shore '' -- Mr. Acker Bilk 1963 : `` Sugar Shack '' -- Jimmy Gilmer and the Fireballs
1964 : `` I Want to Hold Your Hand '' -- The Beatles 1965 : `` Wooly Bully '' -- Sam the Sham & the Pharaohs 1966 : `` Ballad of the Green Berets '' -- S / Sgt
. Barry Sadler 1967 : `` To Sir , with Love '' -- Lulu 1968 : `` Hey Jude '' -- The Beatles 1969 : `` Sugar ,
</item 15>

<item 16>
Go Tell It on the Mountain (song)
3 AM 1965 : Ray Conniff Singers on the album Here We Come A-Caroling 1971 : Bob Marley and the Wailers featuring Peter Tosh on the album The Best of The Wailers
1981 : Anne Murray on the album Christmas Wishes 1990 : Dolly Parton on the album Home for Christmas 1993 : Bruce Cockburn on the album Christmas 1996 : Vanessa
L. Williams on the album Star Bright 1998 : Cece Winans on the album His Gift 1999 : Garth Brooks on the album Garth Brooks and the Magic of Christmas 1999 :
Jewel on the album Joy : A Holiday Collection 2001 : Candi Staton on the album Christmas in My Heart 2001 : Fred Hammond on the album Christmas . Just Remember
2001 : Sara Evans on the album Country Christmas 2001 2002 : Jim Nabors on the album Jim Nabors Christmas 2003 : Oh Susanna on the album Maybe This Christmas
Too ?
</item 16>

<item 17>
Joy to the World (Three Dog Night song)
wikipedia.org/w/index.php?title=Joy_to_the_World_(Three_Dog_Night_song)&oldid=835489072 '' Categories : 1971 singles Billboard Hot 100 number - one singles
Three Dog Night songs Dunhill Records singles Songs written by Hoyt Axton Songs about animals Novelty songs RPM Top Singles number - one singles 1970 songs
Hidden categories : Articles needing additional references from June 2008 All articles needing additional references Articles with hAudio microformats
Singlechart usages for German Singlechart usages for Dutch100 Singlechart usages for UK Singlechart usages for Billboardhot100 Singlechart called without song
Talk Contents About Wikipedia 日本 語 Edit links This page was last edited on 9 April 2018 , at 00 : 34 . Text is available under the Creative Commons Attribution
- ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered
trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
Joy to the World (Three Dog Night song)
When the song hit number 1 on the US Billboard Hot 100 chart in 1971 , Axton and his mother , Mae Axton , became the first mother and son to each have written a
number one pop single in the rock era . Mae Axton co-wrote `` Heartbreak Hotel '' , which was the first number one hit for Elvis Presley . In a 1994 case ,
David P. Jackson filed suit claiming co-authorship of the song and alleging that Axton fraudulently claimed sole authorship . In the suit Jackson claimed that
Axton regularly credited him with co-authorship .
</item 18>

<item 19>
What a Friend We Have in Jesus
`` Merciful '' ) , which is what it is best known by . In 1910 , Daisui Sugitani re-wrote the lyrics in Japanese and changed the title to `` Hoshi no Yo '' ( 星
の 界 , lit . `` World of Stars '' ) . Another version was written by Ryūkō Kawaji with the title `` Hoshi no Sekai '' ( 星 の 世界 , lit . `` World of Stars '' ) .
It is also known by the title `` Tsumitoga o Ninou '' ( つみ と が を に の う , lit . `` To Bear Sin '' ) . The hymn is popular at wedding ceremonies in Japan . In
Indonesia , the hymn is known as `` Yesus Kawan yang Sejati '' and is sung in Indonesian or Batak ( the indigenous language of North Sumatra ) in Manado ,
Maluccan , and Protestant churches ( around 6 % of the population ) .
</item 19>

<item 20>
Joy to the World (Three Dog Night song)
Joy to the World ( Three Dog Night song ) - wikipedia Joy to the World ( Three Dog Night song ) Jump to : navigation , search This article needs additional
citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . (
June 2008 ) ( Learn how and when to remove this template message ) `` Joy to the World '' 1971 French release Single by Three Dog Night from the album Naturally
B - side `` I Can Hear You Calling '' Released February 1971 ( 1971 - 02 ) Format 7 '' 45 RPM Recorded 1970 at American Recording Co .
</item 20>
=== END ITEM id=4d7c7c0b88bdfbe5 ===

=== ITEM id=a5f3eb91e13b8702 ===
Gold sentences and facts:
Sentence 0: Eric Arthur Blair (25 June 1903 – 21 January 1950), better known by his pen name George Orwell, was an English novelist, essayist, journalist, and critic.
  Fact 0.0: Eric Arthur Blair was born on 25 June 1903.
  Fact 0.1: Eric Arthur Blair died on 21 January 1950.
  Fact 0.2: Eric Arthur Blair's pen name was George Orwell.
  Fact 0.3: Eric Arthur Blair is better known as George Orwell.
  Fact 0.4: Eric Arthur Blair was an English novelist.
  Fact 0.5: Eric Arthur Blair was an English essayist.
  Fact 0.6: Eric Arthur Blair was an English journalist.
  Fact 0.7: Eric Arthur Blair was an English critic.
Sentence 1: Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.
  Fact 1.0: Nelson Richard DeMille was born on August 23, 1943.
  Fact 1.1: Nelson Richard DeMille is an American author.
  Fact 1.2: Nelson Richard DeMille writes action adventure novels.
  Fact 1.3: Nelson Richard DeMille writes suspense novels.
Sentence 2:  DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
  Fact 2.0: Nelson Richard DeMille has written under the pen name Jack Cannon.
  Fact 2.1: Nelson Richard DeMille has written under the pen name Kurt Ladner.
  Fact 2.2: Nelson Richard DeMille has written under the pen name Ellen Kay.
  Fact 2.3: Nelson Richard DeMille has written under the pen name Brad Matthews.

Retrieved items:
<item 1>
George Orwell
Eric Arthur Blair (25 June 1903 – 21 January 1950), better known by his pen name George Orwell, was an English novelist, essayist, journalist, and critic.

 His work is marked by lucid prose, awareness of social injustice, opposition to totalitarianism, and outspoken support of democratic socialism.
</item 1>

<item 2>
Lionel Snell
Ramsey Dukes is the current and most well-known pen name of Lionel Snell, a contemporary English magician, publisher and author on magic and philosophy.

 He has also under the pen names Lemuel Johnston.

 Angerford and Lea, Adamai Philotunus and Per Anum Ad Astra.

 His regular satirical column "The Satanist's Diary" was published in the magazine "Aquarian Arrow" during the 1980s and early 1990s under the pen name The Hon
Hugo C StJ l'Estrange and included a multitude of other pen names as contributors.
</item 2>

<item 3>
The Lion's Game
The Lion's Game is a 2000 novel by American author Nelson DeMille.

 It is the second of DeMille's novels to feature the detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New
York City.

 The 2000 novel The Lion’s Game is the sequel to Plum Island and is followed by the 2004 book Night Fall.

 The book also briefly mentions events from other DeMille novels like "The Charm School" and "The Gold Coast", that aren't strictly part of the Corey-universe.
</item 3>

<item 4>
Nelson Algren
Nelson Algren (March 28, 1909 – May 9, 1981) was an American writer.

 He may be best known for "The Man with the Golden Arm", a 1949 novel that won the National Book Award and was adapted as a 1955 film of the same name.
</item 4>

<item 5>
Romeo Nelson
Iromeio "Romeo" Nelson (March 12, 1902 – May 17, 1974) was an American boogie woogie pianist whose recordings from 1929 are regarded as some of the finest, and
certainly the fastest, boogie woogie showpieces on record.
</item 5>

<item 6>
The Panther (novel)
The Panther is a 2012 novel by American author Nelson DeMille.

 It is the sixth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to "The Lion".

 The Panther is followed by DeMille’s 2015 novel, "Radiant Angel".

 Also featured in this novel is DeMille’s other fictional character, Paul Brenner, who appears in The General's Daughter and Up Country.
</item 6>

<item 7>
Robert Calder (writer)
Robert Lorin Calder, a Canadian writer and professor, won the Governor General's Award for English-language non-fiction in 1989 for his "Willie: The Life of W.
Somerset Maugham", a biography based on extensive archival work and interviews with surviving associates of Maugham, in particular Alan Searle.

 Unlike Ted Morgan, who had obtained permission from Maugham's executors to publish from Maugham's letters in his biography (1980), Calder was refused
permission to do so by the Royal Literary Fund and had to rely on paraphrase in referencing Maugham's unpublished correspondence.
</item 7>

<item 8>
Warlord of the Air
The Warlord of the Air is a 1971 British alternate history science fiction novel written by Michael Moorcock.

 It concerns the adventures of Oswald Bastable, an Edwardian era soldier stationed in India, and his adventures in an alternate universe, in his own future,
wherein the First World War never happened.

 It is the first part of Moorcock's 'A Nomad of the Time Streams' trilogy and, in its use of speculative technology (such as airships) juxtaposed against an
Edwardian setting, it is widely considered to be one of the first steampunk novels.

 The novel was first published by Ace Books as part of their Ace Science Fiction Specials series.
</item 8>

<item 9>
Michael Moorcock
Michael John Moorcock (born 18 December 1939) is an English writer, primarily of science fiction and fantasy, who has also published literary novels.

 He is best known for his novels about the character Elric of Melniboné, a seminal influence on the field of fantasy in the 1960s and 1970s.
</item 9>

<item 10>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 10>

<item 11>
Orson Scott Card
Orson Scott Card (born August 24, 1951) is an American novelist, critic, public speaker, essayist, and columnist.

 He writes in several genres but is known best for science fiction.

 His novel "Ender's Game" (1985) and its sequel "Speaker for the Dead" (1986) both won Hugo and Nebula Awards, making Card the only author to win both science
fiction's top U.S. prizes in consecutive years.

 A feature film adaptation of "Ender's Game", which Card co-produced, was released in late October 2013 in Europe and on November 1, 2013, in North America.
</item 11>

<item 12>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 12>

<item 13>
Nathanael West
Nathanael West (born Nathan Weinstein; October 17, 1903 – December 22, 1940) was an American author, screenwriter and satirist.
</item 13>

<item 14>
George Orwell: A Life in Pictures
George Orwell: A Life in Pictures is a 2003 BBC Television docudrama telling the life story of the British author George Orwell.

 Chris Langham plays the part of Orwell.

 No surviving sound recordings or video of the real George Orwell have been found.
</item 14>

<item 15>
George Orwell bibliography
The bibliography of George Orwell includes journalism, essays, novels and non-fiction books written by the British writer Eric Blair (1903–50), either under his
own name or, more usually, under his pen name George Orwell.

 Orwell was a prolific writer on topics related to contemporary English society and literary criticism, whom the British newsweekly "The Economist" in 2008
declared "perhaps the 20th century's best chronicler of English culture."

 His non-fiction cultural and political criticism constitutes the majority of his work, but Orwell also wrote in several genres of fictional literature.
</item 15>

<item 16>
Wild Fire (novel)
Wild Fire is a 2006 novel by American author, Nelson DeMille.

 It is the fourth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to Night Fall and takes place approximately one year later.

 Wild Fire is followed by DeMille’s 2010 novel, The Lion.
</item 16>

<item 17>
The Man with the Golden Arm (novel)
The Man with the Golden Arm is a novel by Nelson Algren, published by Doubleday in November 1949.

 One of the seminal novels of post-World War II American letters, "The Man with the Golden Arm" is widely considered Algren's greatest and most enduring work.

 It won the National Book Award in 1950.
</item 17>

<item 18>
Lewis Nicola
Lewis Nicola (1717 – August 9, 1807) was an Irish-born American military officer, merchant, and writer who held various military and civilian positions
throughout his career.

 Nicola is most notable for authoring the Newburgh letter, which urged George Washington to assume a royal title.

 Born in Dublin, Ireland, Nicola had been an officer in the British Army, serving in Europe before immigrating to the Thirteen Colonies.

 Establishing a residence in Philadelphia with his family, Nicola opened a library in 1767 and was active in colonial philosophical organizations.

 As a result of his work to establish the American Philosophical Society, he was elected as one of its curators.

 When the American Revolution broke out, Nicola offered his services to the colonial government, which eventually appointed him to various positions with local
forces.
</item 18>

<item 19>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 19>

<item 20>
The Lion (2010 novel)
The Lion is a 2010 novel by American author Nelson DeMille.

 It is the fifth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to "Wild Fire".

 The Lion is followed by DeMille’s 2012 novel, "The Panther".
</item 20>
=== END ITEM id=a5f3eb91e13b8702 ===
