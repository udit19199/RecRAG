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

=== ITEM id=30da230207683d68 ===
Gold sentences and facts:
Sentence 0: Transcription occurs in the cell nucleus , where the DNA is held . The DNA structure of the cell is made up of two helixes made up of sugar and phosphate held together by hydrogen bonds between the bases of opposite strands . The sugar and the phosphate in each strand are joined together by stronger phosphodiester covalent bonds . The DNA is `` unzipped '' ( disruption of hydrogen bonds between different single strands ) by the enzyme helicase , leaving the single nucleotide chain open to be copied . RNA polymerase reads the DNA strand from the 3 - prime ( 3 ' ) end to the 5 - prime ( 5 ' ) end , while it synthesizes a single strand of messenger RNA in the 5 ' - to - 3 ' direction . The general RNA structure is very similar to the DNA structure , but in RNA the nucleotide uracil takes the place that thymine occupies in DNA . The single strand of mRNA leaves the nucleus through nuclear pores , and migrates into the cytoplasm .
  Fact 0.0: Transcription occurs in the cell nucleus.
  Fact 0.1: The DNA is held in the cell nucleus.
  Fact 0.2: The DNA structure of the cell is made up of two helixes.
  Fact 0.3: Each helix of the DNA structure is made up of sugar and phosphate.
  Fact 0.4: The two helixes of the DNA structure are held together by hydrogen bonds between the bases of opposite strands.
  Fact 0.5: The sugar and the phosphate in each strand of DNA are joined together by phosphodiester covalent bonds.
  Fact 0.6: The phosphodiester covalent bonds are stronger than the hydrogen bonds.
  Fact 0.7: The DNA is "unzipped" by the enzyme helicase.
  Fact 0.8: The unzipping of the DNA is disruption of hydrogen bonds between different single strands.
  Fact 0.9: Unzipping the DNA leaves the single nucleotide chain open to be copied.
  Fact 0.10: RNA polymerase reads the DNA strand from the 3' end to the 5' end.
  Fact 0.11: While reading the DNA strand, RNA polymerase synthesizes a single strand of messenger RNA.
  Fact 0.12: RNA polymerase synthesizes the messenger RNA in the 5' to 3' direction.
  Fact 0.13: The general RNA structure is very similar to the DNA structure.
  Fact 0.14: In RNA, the nucleotide uracil takes the place that thymine occupies in DNA.
  Fact 0.15: The single strand of messenger RNA leaves the nucleus through nuclear pores.
  Fact 0.16: The single strand of messenger RNA migrates into the cytoplasm.

Retrieved items:
<item 1>
Photosynthesis
ribosome 11 . plastidial DNA 12 . plastoglobule ( drop of lipids ) Main articles : Chloroplast and Thylakoid In photosynthetic bacteria , the proteins that
gather light for photosynthesis are embedded in cell membranes . In its simplest form , this involves the membrane surrounding the cell itself . However , the
membrane may be tightly folded into cylindrical sheets called thylakoids , or bunched up into round vesicles called intracytoplasmic membranes . These
structures can fill most of the interior of a cell , giving the membrane a very large surface area and therefore increasing the amount of light that the
bacteria can absorb . In plants and algae , photosynthesis takes place in organelles called chloroplasts . A typical plant cell contains about 10 to 100
chloroplasts . The chloroplast is enclosed by a membrane . This membrane is composed of a phospholipid inner membrane , a phospholipid outer membrane , and an
intermembrane space . Enclosed by the membrane is an aqueous fluid called the stroma .
</item 1>

<item 2>
Protein biosynthesis
at 22 : 32 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 2>

<item 3>
Protein biosynthesis
The first product of transcription differs in prokaryotic cells from that of eukaryotic cells , as in prokaryotic cells the product is mRNA , which needs no
post-transcriptional modification , whereas , in eukaryotic cells , the first product is called primary transcript , that needs post-transcriptional
modification ( capping with 7 - methyl - guanosine , tailing with a poly A tail ) to give hnRNA ( heterogeneous nuclear RNA ) . hnRNA then undergoes splicing of
introns ( noncoding parts of the gene ) via spliceosomes to produce the final mRNA . Translation ( edit ) Main article : Translation ( biology ) Diagram showing
the process of translation Diagram showing the translation of mRNA and the synthesis of proteins by a ribosome Phenomena of amino acid assembly from RNA . The
synthesis of proteins from RNA is known as translation . In eukaryotes , translation occurs in the cytoplasm , where the ribosomes are located . Ribosomes are
made of a small and large subunit that surround the mRNA .
</item 3>

<item 4>
Protein biosynthesis
( P - bodies ) alternative splicing microRNA Translational Post-translational reversible irreversible Influential people François Jacob Jacques Monod Proteins
Processes Protein biosynthesis Post-translational modification Protein folding Protein targeting Proteome Protein methods Structures Protein structure Protein
structural domains Proteasome Types List of types of proteins List of proteins Membrane protein Globular protein Globulin Albumin Fibrous protein Proteins : key
methods of study Experimental Protein purification Green fluorescent protein Western blot Protein immunostaining Protein sequencing Gel electrophoresis /
Protein electrophoresis Protein immunoprecipitation Peptide mass fingerprinting / Protein mass spectrometry Dual - polarization interferometry Microscale
thermophoresis Chromatin immunoprecipitation Surface plasmon resonance Isothermal titration calorimetry X-ray crystallography Protein NMR Cryo - electron
microscopy Freeze - fracture electron microscopy Bioinformatics Protein structure prediction Protein -- protein docking Protein structural alignment Protein
ontology Protein -- protein interaction prediction Assay Enzyme assay Protein assay Secretion assay Display techniques Bacterial display mRNA display Phage
display Ribosome display Yeast display Super-resolution microscopy Photoactivated localization microscopy Vertico SMI Metabolism portal Retrieved from ``
https://en.wikipedia.org/w/index.
</item 4>

<item 5>
Cellular respiration
Isocitrate is modified to become α - ketoglutarate ( 5 carbons ) , succinyl - CoA , succinate , fumarate , malate , and , finally , oxaloacetate . The net gain
of high - energy compounds from one cycle is 3 NADH , 1 FADH , and 1 GTP ; the GTP may subsequently be used to produce ATP . Thus , the total yield from 1
glucose molecule ( 2 pyruvate molecules ) is 6 NADH , 2 FADH , and 2 ATP . Oxidative phosphorylation Main articles : Oxidative phosphorylation , Electron
transport chain , Electrochemical gradient , and ATP synthase In eukaryotes , oxidative phosphorylation occurs in the mitochondrial cristae . It comprises the
electron transport chain that establishes a proton gradient ( chemiosmotic potential ) across the boundary of inner membrane by oxidizing the NADH produced from
the Krebs cycle . ATP is synthesized by the ATP synthase enzyme when the chemiosmotic gradient is used to drive the phosphorylation of ADP .
</item 5>

<item 6>
Protein biosynthesis
Protein biosynthesis - wikipedia Protein biosynthesis Jump to : navigation , search RNA is transcribed in the nucleus ; once completely processed , it is
transported to the cytoplasm and translated by the ribosome ( shown in very pale grey behind the tRNA ) . Protein synthesis is the process whereby biological
cells generate new proteins ; it is balanced by the loss of cellular proteins via degradation or export . Translation , the assembly of amino acids by ribosomes
, is an essential part of the biosynthetic pathway , along with generation of messenger RNA ( mRNA ) , aminoacylation of transfer RNA ( tRNA ) ,
co-translational transport , and post-translational modification . Protein biosynthesis is strictly regulated at multiple steps . They are principally during
transcription ( phenomena of RNA synthesis from DNA template ) and translation ( phenomena of amino acid assembly from RNA ) . The cistron DNA is transcribed
into the first of a series of RNA intermediates . The last version is used as a template in synthesis of a polypeptide chain . Protein will often be synthesized
directly from genes by translating mRNA .
</item 6>

<item 7>
Protein biosynthesis
Transcription occurs in the cell nucleus , where the DNA is held . The DNA structure of the cell is made up of two helixes made up of sugar and phosphate held
together by hydrogen bonds between the bases of opposite strands . The sugar and the phosphate in each strand are joined together by stronger phosphodiester
covalent bonds . The DNA is `` unzipped '' ( disruption of hydrogen bonds between different single strands ) by the enzyme helicase , leaving the single
nucleotide chain open to be copied . RNA polymerase reads the DNA strand from the 3 - prime ( 3 ' ) end to the 5 - prime ( 5 ' ) end , while it synthesizes a
single strand of messenger RNA in the 5 ' - to - 3 ' direction . The general RNA structure is very similar to the DNA structure , but in RNA the nucleotide
uracil takes the place that thymine occupies in DNA . The single strand of mRNA leaves the nucleus through nuclear pores , and migrates into the cytoplasm .
</item 7>

<item 8>
Protein biosynthesis
Protein will often be synthesized directly from genes by translating mRNA . However , when a protein must be available on short notice or in large quantities ,
a protein precursor is produced . A proprotein is an inactive protein containing one or more inhibitory peptides that can be activated when the inhibitory
sequence is removed by proteolysis during posttranslational modification . A preprotein is a form that contains a signal sequence ( an N - terminal signal
peptide ) that specifies its insertion into or through membranes , i.e. , targets them for secretion . The signal peptide is cleaved off in the endoplasmic
reticulum . Preproproteins have both sequences ( inhibitory and signal ) still present . In protein synthesis , a succession of tRNA molecules charged with
appropriate amino acids are brought together with an mRNA molecule and matched up by base - pairing through the anti-codons of the tRNA with successive codons
of the mRNA . The amino acids are then linked together to extend the growing protein chain , and the tRNAs , no longer carrying amino acids , are released .
</item 8>

<item 9>
DNA
Genes and genomes Further information : Cell nucleus , Chromatin , Chromosome , Gene , and Noncoding DNA Genomic DNA is tightly and orderly packed in the
process called DNA condensation , to fit the small available volumes of the cell . In eukaryotes , DNA is located in the cell nucleus , with small amounts in
mitochondria and chloroplasts . In prokaryotes , the DNA is held within an irregularly shaped body in the cytoplasm called the nucleoid . The genetic
information in a genome is held within genes , and the complete set of this information in an organism is called its genotype . A gene is a unit of heredity and
is a region of DNA that influences a particular characteristic in an organism . Genes contain an open reading frame that can be transcribed , and regulatory
sequences such as promoters and enhancers , which control transcription of the open reading frame . In many species , only a small fraction of the total
sequence of the genome encodes protein . For example , only about 1.5 % of the human genome consists of protein - coding exons , with over 50 % of human DNA
consisting of non-coding repetitive sequences .
</item 9>

<item 10>
Small intestine
This is because the cellulose is made out of beta - glucose , making the inter-monosaccharidal bindings different from the ones present in starch , which
consists of alpha - glucose . Humans lack the enzyme for splitting the beta - glucose - bonds , something reserved for herbivores and bacteria from the large
intestine . Absorption ( edit ) Digested food is now able to pass into the blood vessels in the wall of the intestine through either diffusion or active
transport . The small intestine is the site where most of the nutrients from ingested food are absorbed . The inner wall , or mucosa , of the small intestine is
lined with simple columnar epithelial tissue . Structurally , the mucosa is covered in wrinkles or folds called plicae circulares , which are considered
permanent features in the wall of the organ . They are distinct from rugae which are considered non-permanent or temporary allowing for distention and
contraction . From the plicae circulares project microscopic finger - like pieces of tissue called villi ( Latin for `` shaggy hair '' ) . The individual
epithelial cells also have finger - like projections known as microvilli .
</item 10>

<item 11>
Protein biosynthesis
Ribosomes are made of a small and large subunit that surround the mRNA . In translation , messenger RNA ( mRNA ) is decoded to produce a specific polypeptide
according to the rules specified by the trinucleotide genetic code . This uses an mRNA sequence as a template to guide the synthesis of a chain of amino acids
that form a protein . Translation proceeds in four phases : activation , initiation , elongation , and termination ( all describing the growth of the amino acid
chain , or polypeptide that is the product of translation ) . In activation , the correct amino acid ( AA ) is joined to the correct transfer RNA ( tRNA ) .
While this is not , in the technical sense , a step in translation , it is required for translation to proceed . The AA is joined by its carboxyl group to the 3
' OH of the tRNA by an ester bond . When the tRNA has an amino acid linked to it , it is termed `` charged '' . Initiation involves the small subunit of the
ribosome binding to 5 ' end of mRNA with the help of initiation factors ( IF ) , other proteins that assist the process .
</item 11>

<item 12>
Protein biosynthesis
Serine -- Tyrosine -- Glycine p - Hydroxybenzylidene - imidazolinone formation Histidine -- Tyrosine -- Glycine 4 - ( p - hydroxybenzylidene ) - 5 -
imidazolinone formation Crosslinks between four AAs Allysine - Allysine - Allysine - Lysine Desmosine Gene expression Introduction to genetics Genetic code
Central dogma DNA → RNA → Protein Special transfers RNA → RNA RNA → DNA Protein → Protein Transcription Types Bacterial Eukaryotic Key elements Transcription
factor RNA polymerase Promoter Post-transcription Precursor mRNA ( pre-mRNA / hnRNA ) 5 ' capping Splicing Polyadenylation Histone acetylation and deacetylation
Translation Types Prokaryotic Eukaryotic Key elements Ribosome Transfer RNA ( tRNA ) Ribosome - nascent chain complex ( RNC ) Post-translational modification (
functional groups peptides structural changes ) Regulation Epigenetic imprinting Transcriptional Gene regulatory network cis - regulatory element lac operon
Post-transcriptional sequestration ( P - bodies ) alternative splicing microRNA Translational Post-translational reversible irreversible
</item 12>

<item 13>
Protein biosynthesis
The termini and side - chains of the polypeptide may be subjected to post-translational modification . These modifications may be required for correct cellular
localisation or the natural function of the protein . During and after synthesis , polypeptide chains often fold to assume , so called , native secondary and
tertiary structures . This is known as protein folding and is typically required for the natural function of the protein . See also ( edit ) Central dogma of
molecular biology Cistron Gene expression Genetic code Operon Peptide synthesis Protein production References ( edit ) Jump up ^ Kafri M , Metzl - Raz E , Jona
G , Barkai N. 2016 . The Cost of Protein Production . Cell Rep 14 : 22 -- 31 . https://dx.doi.org/10.1016/j.celrep.2015.12.015 ^ Jump up to : Alberts , Bruce (
2002 ) . Molecular biology of the cell . New York : Garland Science . p. 760 . ISBN 0 - 8153 - 3218 - 1 . Jump up ^ Alberts , Bruce .
</item 13>

<item 14>
Protein biosynthesis
Jump up ^ Alberts , Bruce . Molecular Biology of the Cell , 5e . New York : Garland Science , 2008 . External links ( edit ) Interactive Java simulation of
transcription initiation . From Center for Models of Life at the Niels Bohr Institute . A website focused primarily on Protein Synthesis . Protein primary
structure and posttranslational modifications General Peptide bond Protein biosynthesis Proteolysis Racemization N-O acyl shift N terminus Acetylation
Carbamylation Formylation Glycation Methylation Myristoylation ( Gly ) C terminus Amidation Glycosyl phosphatidylinositol ( GPI ) O - methylation Detyrosination
Single specific AAs Serine / Threonine Phosphorylation Dephosphorylation Glycosylation Methylidene - imidazolone ( MIO ) formation Tyrosine Phosphorylation
Dephosphorylation Sulfation Porphyrin ring linkage Adenylylation Flavin linkage Topaquinone ( TPQ ) formation Detyrosination Cysteine Palmitoylation Prenylation
Aspartate Succinimide formation Glutamate Carboxylation Methylation
</item 14>

<item 15>
Protein biosynthesis
This whole complex of processes is carried out by the ribosome , formed of two main chains of RNA , called ribosomal RNA ( rRNA ) , and more than 50 different
proteins . The ribosome latches onto the end of an mRNA molecule and moves along it , capturing loaded tRNA molecules and joining together their amino acids to
form a new protein chain . Protein biosynthesis , although very similar , is different for prokaryotes and eukaryotes . Contents ( hide ) 1 Transcription 2
Translation 3 Events during or following protein translation 4 See also 5 References 6 External links Transcription ( edit ) Main article : Transcription (
genetics ) Diagram showing the process of transcription Phenomena of RNA synthesis from DNA template In transcription an mRNA chain is generated , with one
strand of the DNA double helix in the genome as a template . This strand is called the template strand . Transcription can be divided into 3 stages : initiation
, elongation , and termination , each regulated by a large number of proteins such as transcription factors and coactivators that ensure that the correct gene
is transcribed . Transcription occurs in the cell nucleus , where the DNA is held .
</item 15>

<item 16>
DNA
In 1934 , Koltsov contended that the proteins that contain a cell 's genetic information replicate . See : Koltzoff N ( October 1934 ) . `` The structure of the
chromosomes in the salivary glands of Drosophila '' . Science . 80 ( 2075 ) : 312 -- 3 . doi : 10.1126 / science. 80.2075. 312 . PMID 17769043 . From page 313 :
`` I think that the size of the chromosomes in the salivary glands ( of Drosophila ) is determined through the multiplication of genonemes . By this term I
designate the axial thread of the chromosome , in which the geneticists locate the linear combination of genes ; ... In the normal chromosome there is usually
only one genoneme ; before cell - division this genoneme has become divided into two strands . '' Jump up ^ Soyfer VN ( September 2001 ) . `` The consequences
of political dictatorship for Russian science '' . Nature Reviews . Genetics . 2 ( 9 ) : 723 -- 9 .
</item 16>

<item 17>
Protein biosynthesis
Prenylation Aspartate Succinimide formation Glutamate Carboxylation Methylation Polyglutamylation Polyglycylation Asparagine Deamidation Glycosylation Glutamine
Transglutamination Lysine Methylation Acetylation Acylation Adenylylation Hydroxylation Ubiquitination Sumoylation ADP - ribosylation Deamination Oxidative
deamination to aldehyde O - glycosylation Imine formation Glycation Carbamylation Succinylation Arginine Citrullination Methylation ADP - ribosylation Proline
Hydroxylation Histidine Diphthamide formation Adenylylation Tryptophan C - mannosylation Crosslinks between two AAs Cysteine - Cysteine Disulfide bond
Methionine - Hydroxylysine Sulfilimine bond Lysine - Tyrosylquinone Lysine tyrosylquinone ( LTQ ) formation Tryptophan - Tryptophylquinone Tryptophan
tryptophylquinone ( TTQ ) formation Three consecutive AAs ( chromophore formation ) Serine -- Tyrosine -- Glycine p - Hydroxybenzylidene -
</item 17>

<item 18>
ATP synthase
Large - enough quantities of ATP cause it to create a transmembrane proton gradient , this is used by fermenting bacteria that do not have an electron transport
chain , but rather hydrolyze ATP to make a proton gradient , which they use to drive flagella and the transport of nutrients into the cell . In respiring
bacteria under physiological conditions , ATP synthase , in general , runs in the opposite direction , creating ATP while using the proton motive force created
by the electron transport chain as a source of energy . The overall process of creating energy in this fashion is termed oxidative phosphorylation . The same
process takes place in the mitochondria , where ATP synthase is located in the inner mitochondrial membrane and the F - part projects into mitochondrial matrix
. The consumption of ATP by ATP - synthase pumps proton cations into the matrix . Evolution ( edit ) The evolution of ATP synthase is thought to have been
modular whereby two functionally independent subunits became associated and gained new functionality . This association appears to have occurred early in
evolutionary history , because essentially the same structure and activity of ATP synthase enzymes are present in all kingdoms of life .
</item 18>

<item 19>
DNA
This information is replicated as and when the two strands separate . A large part of DNA ( more than 98 % for humans ) is non-coding , meaning that these
sections do not serve as patterns for protein sequences . The two strands of DNA run in opposite directions to each other and are thus antiparallel . Attached
to each sugar is one of four types of nucleobases ( informally , bases ) . It is the sequence of these four nucleobases along the backbone that encodes
biological information . RNA strands are created using DNA strands as a template in a process called transcription . Under the genetic code , these RNA strands
are translated to specify the sequence of amino acids within proteins in a process called translation . Within eukaryotic cells , DNA is organized into long
structures called chromosomes . During cell division these chromosomes are duplicated in the process of DNA replication , providing each cell its own complete
set of chromosomes . Eukaryotic organisms ( animals , plants , fungi and protists ) store most of their DNA inside the cell nucleus and some of their DNA in
organelles , such as mitochondria or chloroplasts .
</item 19>

<item 20>
Protein biosynthesis
Elongation occurs when the next aminoacyl - tRNA ( charged tRNA ) in line binds to the ribosome along with GTP and an elongation factor . Termination of the
polypeptide happens when the A site of the ribosome faces a stop codon ( UAA , UAG , or UGA ) . When this happens , no tRNA can recognize it , but releasing
factor can recognize nonsense codons and causes the release of the polypeptide chain . The capacity of disabling or inhibiting translation in protein
biosynthesis is used by some antibiotics such as anisomycin , cycloheximide , chloramphenicol , tetracycline , streptomycin , erythromycin , puromycin , etc .
Events during or following protein translation ( edit ) Main articles : Proteolysis , Posttranslational modification , and Protein folding Events that occur
during or following biosynthesis include proteolysis , post-translational modification and protein folding . Proteolysis may remove N - terminal , C - terminal
or internal amino - acid residues or peptides from the polypeptide .
</item 20>
=== END ITEM id=30da230207683d68 ===

=== ITEM id=f2f644c21d50bd12 ===
Gold sentences and facts:
Sentence 0: Originally an ordinary man by the name of Nick Chopper ( the name first appearing in The Marvelous Land of Oz ) , the Tin Woodman used to make his living chopping down trees in the forests of Oz , as his father had before him . The Wicked Witch of the East enchanted his axe to prevent him from marrying his sweetheart , after being bribed by the lazy old woman who kept the Munchkin maiden as a servant , and did not wish to lose her . ( In a later book of the series , The Tin Woodman of Oz , the woman is said to be the Witch 's servant , and it is the Witch herself who decides to enchant Nick 's axe . ) The enchanted axe chopped off his limbs , one by one . Each time he lost a limb , Ku - Klip the tinsmith replaced it with a prosthetic limb made of tin . Finally , nothing was left of him but tin . However , Ku - Klip neglected to replace his heart . Once Nick Chopper was made entirely of tin , he was no longer able to love the lady he had fallen for .
  Fact 0.0: Nick Chopper was originally an ordinary man.
  Fact 0.1: The name Nick Chopper first appears in The Marvelous Land of Oz.
  Fact 0.2: Nick Chopper used to make his living chopping down trees in the forests of Oz.
  Fact 0.3: Nick Chopper's father had also chopped down trees in the forests of Oz.
  Fact 0.4: The Wicked Witch of the East enchanted Nick Chopper's axe to prevent him from marrying his sweetheart.
  Fact 0.5: The Wicked Witch of the East was bribed to do this by the lazy old woman who kept the Munchkin maiden as a servant.
  Fact 0.6: The lazy old woman did not wish to lose the Munchkin maiden servant.
  Fact 0.7: In a later book of the series, The Tin Woodman of Oz, the woman is said to be the Witch's servant.
  Fact 0.8: In The Tin Woodman of Oz, the Witch herself decides to enchant Nick's axe.
  Fact 0.9: The enchanted axe chopped off Nick Chopper's limbs one by one.
  Fact 0.10: Each time Nick lost a limb, Ku-Klip the tinsmith replaced it with a prosthetic limb made of tin.
  Fact 0.11: Finally, nothing was left of Nick Chopper but tin.
  Fact 0.12: Ku-Klip neglected to replace Nick Chopper's heart.
  Fact 0.13: Once Nick Chopper was made entirely of tin, he was no longer able to love the lady he had fallen for.
Sentence 1: In The Wonderful Wizard of Oz , Dorothy Gale befriends the Tin Woodman after they find him rusted in the forest , as he was caught in rain , and use his oil can to release him . He follows her to the Emerald City to get a heart from The Wizard . They are joined on their adventure by the Scarecrow and the Cowardly Lion . The Wizard sends Dorothy and her friends to the Winkie Country to kill the Wicked Witch of the West . The Tin Woodman 's axe proves useful in this journey , both for chopping wood to create a bridge or raft as needed , and for chopping the heads off animals that threaten the party . When the Winged monkeys are sent by the Witch of the West against the group , they throw the Tin Woodman from a great height , damaging him badly . However Winkie Tinsmiths are able to repair him after the death of the Witch .
  Fact 1.0: In The Wonderful Wizard of Oz, Dorothy Gale befriends the Tin Woodman.
  Fact 1.1: Dorothy and her friends find the Tin Woodman rusted in the forest.
  Fact 1.2: The Tin Woodman was caught in rain.
  Fact 1.3: Dorothy uses the Tin Woodman's oil can to release him.
  Fact 1.4: The Tin Woodman follows Dorothy to the Emerald City to get a heart from the Wizard.
  Fact 1.5: The Scarecrow and the Cowardly Lion join Dorothy and the Tin Woodman on their adventure.
  Fact 1.6: The Wizard sends Dorothy and her friends to the Winkie Country to kill the Wicked Witch of the West.
  Fact 1.7: The Tin Woodman's axe proves useful on this journey for chopping wood to create a bridge or raft as needed.
  Fact 1.8: The Tin Woodman's axe is useful for chopping the heads off animals that threaten the party.
  Fact 1.9: The Winged Monkeys are sent by the Witch of the West against the group.
  Fact 1.10: The Winged Monkeys throw the Tin Woodman from a great height.
  Fact 1.11: The fall damages the Tin Woodman badly.
  Fact 1.12: Winkie Tinsmiths are able to repair the Tin Woodman after the death of the Witch.
Sentence 2: His desire for a heart notably contrasts with the Scarecrow 's desire for brains , reflecting a common debate between the relative importance of the mind and the emotions . This occasions philosophical debate between the two friends as to why their own choices are superior ; neither convinces the other , and Dorothy , listening , is unable to decide which one is right . Symbolically , because they remain with Dorothy throughout her quest , she is provided with both and need not select . The Tin Woodman states unequivocally that he has neither heart nor brain , but cares nothing for the loss of his brain . Towards the end of the novel , though , Glinda praises his brain as not quite that of the Scarecrow 's .
  Fact 2.0: The Tin Woodman's desire for a heart notably contrasts with the Scarecrow's desire for brains.
  Fact 2.1: The contrast reflects a common debate between the relative importance of the mind and the emotions.
  Fact 2.2: The two friends have a philosophical debate about why their own choices are superior.
  Fact 2.3: Neither friend convinces the other in that debate.
  Fact 2.4: Dorothy, listening, is unable to decide which one is right.
  Fact 2.5: Symbolically, because the Tin Woodman and the Scarecrow remain with Dorothy throughout her quest, she is provided with both a heart and a brain and need not select.
  Fact 2.6: The Tin Woodman states unequivocally that he has neither heart nor brain.
  Fact 2.7: The Tin Woodman cares nothing for the loss of his brain.
  Fact 2.8: Towards the end of the novel, Glinda praises the Tin Woodman's brain.
  Fact 2.9: Glinda says the Tin Woodman's brain is not quite that of the Scarecrow.

Retrieved items:
<item 1>
Tin Woodman
The Wizard turns out to be a `` humbug '' and can only provide a placebo heart made of silk and filled with sawdust . However , this is enough to please the Tin
Woodman , who , with or without a heart , was all along the most tender and emotional of Dorothy 's companions ( just as the Scarecrow was the wisest and the
Cowardly Lion the bravest ) . When he accidentally crushes an insect , he is grief - stricken and , ironically , claims that he must be careful about such
things , while those with hearts do not need such care . This tenderness remains with him throughout the series , as in The Patchwork Girl of Oz , where he
refuses to let a butterfly be maimed for the casting of a spell . When Dorothy returns home to her farm in Kansas , the Tin Woodman returns to the Winkie
Country to rule as emperor . Later , he has his subjects construct a palace made entirely of tin -- from the architecture all the way down to the flowers in the
garden . Baum emphasized that the Tin Woodman remains alive , in contrast to the windup mechanical man Tik - Tok Dorothy meets in a later book .
</item 1>

<item 2>
Tin Woodman
Haley also portrayed the Tin Man 's Kansas counterpart , Hickory ( one of Aunt Em and Uncle Henry 's farmworkers ) . Screenwriter Noel Langley created this
character for the film . Hickory helps Zeke ( Lion 's alter ego ) lower a bed into its place on a wagon at the farm . Unlike Zeke , Hickory and Hunk ( Scarecrow
's alter ego ) lose their hats with Uncle Henry as they struggle to open the cellar when the tornado approaches the farm . He reunites with Dorothy when she
awakes from being unconscious . Hickory is seen with Aunt Em , Uncle Henry , Zeke , and Hunk as well as Professor Marvel ( The Wizard 's alter ego ) . In the
original Broadway version of The Wiz , Tiger Haynes played the Tinman , a human woodcutter who became tin after the Wicked Witch of the East cursed his axe to
chop him up ( as in the book ) . Nipsey Russell played the Tinman in the film adaptation of The Wiz .
</item 2>

<item 3>
Tin Woodman
Toward the end , he hugged the Wizard ( Joel Grey ) saying to him `` Thank you from the bottom of my heart ! '' . In 1996 , they made a cartoon animated The Oz
Kids . He has a son named Tin Boy . Like his father he can cut wood with his ax . And he has to be careful with water and snow or he 'll be rust . His voice
played by Andy Milder . Hiroki Tsujiai from Ultra Maniac dresses as the Tin Man in the costume party . James Kall portrayed the Tin Man in the 2001 ABC
miniseries Life with Judy Garland : Me and My Shadows . The Muppet Gonzo plays a similar role , the Tin Thing , in 2005 's television film The Muppets ' Wizard
of Oz . In this version , he is the Wicked Witch 's research assistant , transformed into a robot to prevent him wanting a day off to marry Camilla . Gonzo 's
other role is himself . He appears at the end of this film in the Muppets ' show .
</item 3>

<item 4>
Tin Woodman
One passage in The Road to Oz , by Baum himself , wherein the Woodman attends Ozma 's birthday party accompanied by a Winkie band playing a song called `` There
's No Plate Like Tin , '' strongly implies that this is the case . Another explanation may be that the Woodman is chiefly made of tin , with iron joints ; in
some of the illustrations , his joints are a different color from the rest of his body . In Alexander Volkov 's Russian adaptation of The Wonderful Wizard of Oz
, Volkov avoided this problem by the translation of `` The Tin Woodman '' as the `` Iron Woodchopper '' . The Tin Woodman appeared in most of the Oz books that
followed . He is a major character in the comic page Baum wrote with Walt McDougall in 1904 - 05 , Queer Visitors from the Marvelous Land of Oz . In Ozma of Oz
, he commands Princess Ozma 's army , and is briefly turned into a tin whistle . In Dorothy and the Wizard in Oz , he serves as defense counsel in the trial of
Eureka .
</item 4>

<item 5>
Tin Woodman
To prevent himself from completely becoming tin , Stanum seeks out help from Zelena ( now the Wicked Witch of the West ) at the Emerald City of Oz . Zelena
agrees to help him seek out the Crimson Heart , which can save him . During their quest , Stanum tells Zelena that she does n't have to be lonely but she is
doing her best to deny his advice . Suddenly , a lion comes of nowhere to attack Stanum , and Zelena uses her magic to make the lion go away ( at this point the
lion has become as Zelena would put it , cowardly ) . When they finally arrived to the location of the Crimson Heart , the two learned that the only way to make
it work is through the absorption of another person 's magic . Unfortunately Zelena 's actions and selfish greed for magic causes her to betray Stanum , whom
she suspect was aligned with Dorothy by keeping the Crimson Heart for herself , leaving Stanum to transform into the Tin Man permanently . Some time later ,
when Robin Hood arrives in Oz in the episode `` Heart of Gold '' , the Tin Man is seen on the side of the Yellow Brick Road , torn apart .
</item 5>

<item 6>
Tin Woodman
Baum Illustrators William Wallace Denslow Frank Kramer Dirk Gringhuis Dick Martin Eric Shanower William Stout Adaptations and other derivative works Films The
Fairylogue and Radio - Plays ( 1908 ) The Wonderful Wizard of Oz ( 1910 ) Dorothy and the Scarecrow in Oz ( 1910 ) The Land of Oz ( 1910 ) John Dough and the
Cherub ( 1910 ) The Patchwork Girl of Oz ( 1914 ) The Magic Cloak of Oz ( 1914 ) His Majesty ,
</item 6>

<item 7>
Tin Woodman
`` Following the Yellow Brick Road : How the United States Adopted the Gold Standard '' Economic Perspectives . Volume : 26 . Issue : 2 . 2002 . also online
here Ziaukas , Tim . `` 100 Years of Oz : Baum 's ' Wizard of Oz ' as Gilded Age Public Relations '' in Public Relations Quarterly , Fall 1998 The Wonderful
Wizard of Oz Canonical books L. Frank Baum The Wonderful Wizard of Oz ( 1900 ) The Marvelous Land of Oz ( 1904 ) Ozma of Oz ( 1907 ) Dorothy and the Wizard in
Oz ( 1908 ) The Road to Oz ( 1909 ) The Emerald City of Oz ( 1910 ) The Patchwork Girl of Oz ( 1913 ) Tik - Tok of Oz ( 1914 ) The Scarecrow of Oz ( 1915 )
Rinkitink in Oz ( 1916 ) The Lost Princess of Oz ( 1917 ) The Tin Woodman of Oz ( 1918 ) The Magic of Oz ( 1919 ) Glinda of Oz ( 1920 ) Ruth Plumly Thompson The
Royal Book of Oz ( 1921 ) Kabumpo in Oz
</item 7>

<item 8>
Tin Woodman
They built a story around them , added Dorothy , and added a series of lessons to the effect that everyone possesses the resources they need ( such as brains ,
a heart and courage ) if only they had self - confidence . The Wonderful Wizard of Oz was a children 's book , of course , but as Baum warned in the preface ,
it was a `` modernized '' fairy tale as well . The Tin Man -- the human turned into a machine -- was a common feature in political cartoons and in
advertisements in the 1890s . Indeed , he had been part of European folk art for 300 years . In political interpretations of The Wonderful Wizard of Oz , the
Tin Woodman is supposedly described as a worker , dehumanized by industrialization . The Tin Woodman little by little lost his natural body and had it replaced
by metal ; so he has lost his heart and can not move without the help of farmers ( represented by the Scarecrow ) ; in reality he has a strong sense of
cooperation and love , which needs only an infusion of self - confidence to be awakened . In the 1890s many argued that to secure a political revolution a
coalition of Farmers and Workers was needed .
</item 8>

<item 9>
Tin Woodman
The movie shows him moving through a colorful Oz city with his brand - new mechanical heart , before meeting a reddish female Tin Woman ( or robot ? ) to whom
he gives the heart . She proceeds to cruelly play with the heart . An internet - collaboration , CG animated feature based on Baum 's book The Tin Woodman of Oz
was produced by A : M Films , and completed in 2009 . In 2010 , Whitestone Motion Pictures produced a 23 - minute live - action short film , Heartless : The
Story of the Tin Man . The film is based on the book The Tin Woodman of Oz , where Woot the Wanderer visits the Tin Man and asks how he came to be made of tin .
In the film , the Tin Man appears to be more steam - or coal - powered . His chest cavity is covered by a door which reads `` Pedudoe Tin Co . '' but this is a
reference to the workings of the film company , and not a reference to any Oz book or material . The movie was made available for free viewing online and free
downloading of its soundtrack .
</item 9>

<item 10>
Tin Woodman
The movie was made available for free viewing online and free downloading of its soundtrack . In the 2013 prequel , Oz the Great and Powerful , although the Tin
Woodman does not physically appear , the film introduces his creator , the Master Tinker , portrayed by Bill Cobbs . Tin Man appears in the animated film
Legends of Oz : Dorothy 's Return ( which is based on Dorothy of Oz ) , voiced by Kelsey Grammer . The Woodsman , a 2012 stage play written by James Ortiz with
music by Edward W. Hardy , tells the backstory of the Tin Man , using puppetry , movement , and music . The play has received multiple Off Broadway productions
, and won a 2016 Obie Award for Ortiz 's puppet design . In the TV series Emerald City , the Tin Woodman equivalent is Jack ( Gerran Howell ) , a friend of the
enigmatic Tip , who helps ' him ' escape from his imprisonment by a witch . When it is revealed that Tip is actually a girl whose true identity was suppressed
by a potion , her strained emotional state causes her to push Jack over a balcony after he kisses her .
</item 10>

<item 11>
Tin Woodman
( 1987 ) The Wonderful Galaxy of Oz ( 1990 ) Twister ( 1994 ) The Dark Tower IV : Wizard and Glass ( 1997 ) Tin Man ( 2007 ) Dorothy Must Die ( 2014 ) The
Wicked Will Rise ( 2015 ) The Wicked Years Wicked Son of a Witch A Lion Among Men Out of Oz Wicked ( musical ) Characters Others Rainbow Road to Oz MÄR The
Wizard of Oz ( pinball ) The Wizard of Oz ( arcade game ) Related The International Wizard of Oz Club The Baum Bugle Portal The Wicked Years by Gregory Maguire
Books Wicked Son of a Witch A Lion Among Men Out of Oz Characters Elphaba Glinda Wizard of Oz Boq Nessarose Stage adaptation Wicked awards and nominations album
Songs `` No One Mourns the Wicked '' `` Dear Old Shiz '' `` The Wizard and I '' `` What is this Feeling ? ''
</item 11>

<item 12>
Tin Woodman
( In a later book of the series , The Tin Woodman of Oz , the woman is said to be the Witch 's servant , and it is the Witch herself who decides to enchant Nick
's axe . ) The enchanted axe chopped off his limbs , one by one . Each time he lost a limb , Ku - Klip the tinsmith replaced it with a prosthetic limb made of
tin . Finally , nothing was left of him but tin . However , Ku - Klip neglected to replace his heart . Once Nick Chopper was made entirely of tin , he was no
longer able to love the lady he had fallen for . In The Wonderful Wizard of Oz , Dorothy Gale befriends the Tin Woodman after they find him rusted in the forest
, as he was caught in rain , and use his oil can to release him . He follows her to the Emerald City to get a heart from The Wizard . They are joined on their
adventure by the Scarecrow and the Cowardly Lion . The Wizard sends Dorothy and her friends to the Winkie Country to kill the Wicked Witch of the West .
</item 12>

<item 13>
Tin Woodman
In an episode of The World 's Greatest Super Friends , Superman temporarily became the Tin Man after a tornado took him , Wonder Woman , and Aquaman to Mister
Mxyzptlk 's planet of Oz . In a 1981 episode of Scooby - Doo and Scrappy - Doo , Scrappy is dressed as the Tin Man after a tornado took him , Shaggy , and
Scooby to `` Ahz '' , a direct spoof of Oz with a different spelling by its enunciation . In 1985 , the Tin Woodman appeared in the educational film Act on
Arthritis as well as in promotional commercials . Roger Daltrey portrayed this character in the 1995 television stage performance The Wizard of Oz in Concert :
Dreams Come True . The Kansas farmworker Hickory does not appear in this production . Daltrey performed a rock and roll tempo of `` If I Only Had a Heart '' in
which he swung his microphone mimicking his Who persona . He also performed the bridge verses sung by the Tin Man in Nathan Lane 's long version of `` If I Only
Had the Nerve '' .
</item 13>

<item 14>
Tin Woodman
Tin Woodman Cowardly Lion Jack Pumpkinhead Tik - Tok Sawhorse Trot Hungry Tiger Good Witch of the North Glinda , the Good Witch of the South Wicked Witch of the
West Wicked Witch of the East Aunt Em Uncle Henry Betsy Bobbin Billina Boq Button - Bright Cap'n Bill Eureka Herby Jellia Jamb Jenny Jump Jinjur Jinnicky the
Red Jinn John Dough Kabumpo Mombi Munchkins Nome King Ojo the Lucky Pastoria Patchwork Girl Peter Brown Pigasus Polychrome Queen Lurline Shaggy Man Soldier with
the Green Whiskers Winged monkeys Woggle - Bug Other writers Authors John R. Neill Jack Snow Rachel Cosgrove Payes Eloise Jarvis McGraw Dick Martin Alexander
Volkov Gregory Maguire Sherwood Smith Roger S.
</item 14>

<item 15>
Tin Woodman
) Ozland ( 2014 ) Guardians of Oz ( 2015 ) Tom and Jerry : Back to Oz ( 2016 ) Stage The Wizard of Oz ( 1902 ) The Woggle - Bug ( 1905 ) The Tik - Tok Man of Oz
( 1913 ) The Wizard of Oz ( 1942 ) The Wiz ( 1974 ) The Marvelous Land of Oz ( 1981 ) The Wizard of Oz ( 1987 ) The Wonderful Wizard of Oz ( 2000 ) The Wizard
of Oz ( 2011 ) The Woodsman ( 2012 ) Television Tales of the Wizard of Oz ( 1961 ) Off to See the Wizard ( 1967 ) The Wonderful Wizard of Oz ( 1986 ) The Wizard
of Oz ( 1990 ) The Oz Kids ( 1996 ) Lost in Oz ( 2002 ) Once Upon a Time ( since 2011 ) The Wiz Live !
</item 15>

<item 16>
Tin Woodman
) The Magical Mimics in Oz ( 1946 ) The Shaggy Man of Oz ( 1949 ) The Hidden Valley of Oz ( 1951 ) Merry Go Round in Oz ( 1963 ) Yankee in Oz ( 1972 ) The
Enchanted Island of Oz ( 1976 ) The Forbidden Fountain of Oz ( 1980 ) The Ozmapolitan of Oz ( 1986 ) The Wicked Witch of Oz ( 1993 ) The Giant Garden of Oz (
1993 ) The Runaway in Oz ( 1995 ) The Rundelstone of Oz ( 2000 ) The Emerald Wand of Oz ( 2005 ) Trouble Under Oz ( 2006 ) Alternate Dorothy of Oz ( 1989 )
Locations and elements Land of Oz Emerald City Munchkin Country Gillikin Country Winkie Country Quadling Country Yellow brick road Oogaboo Deadly Desert
Nonestica Forest of Burzee Land of Ev Merryland Mo Ix Nome Kingdom Noland Ruby slippers Silver Shoes The Oz Film Manufacturing Company Characters Dorothy Gale
Toto Princess Ozma The Wizard of Oz Scarecrow Tin Woodman Cowardly Lion Jack Pumpkinhead Tik - Tok Sawhorse Trot Hungry Tiger
</item 16>

<item 17>
Tin Woodman
He is also featured in an end credits song entitled `` Rusted . '' Mickey Mouse Clubhouse did a parody special entitled `` The Wizard of Dizz , '' in which the
role of the Tin Man is played by Mickey Mouse . The parody The Muppets ' Wizard of Oz featured Gonzo the Great in the role of the Tin Man . In the game Code
Name : S.T.E.A.M. , Tin Man , along with other Oz characters , is a playable character . His design is more based on Japanese culture and he have the ability to
give steam to allies . The Tin Woodman appears as a major antagonist in Danielle Paige 's Dorothy Must Die novel series . In this series , Dorothy and her
friends have been corrupted by Dorothy 's use of magic and the ' magic ' in the gifts they received from the Wizard , with the Tin Woodman now driven by a
twisted ' love ' for Dorothy that is nevertheless unrequited . He is described as possessing a more twisted appearance , with his legs compared to horses ' legs
and his hands possessing knives for fingers .
</item 17>

<item 18>
Tin Woodman
When they get to the heart , Zelena picks it up and felt some of her magic draining . When Zelena claims that Dorothy Gale put Stanum up to this task , Stanum
commented that he never met Dorothy . He also stated that Zelena once claimed on the day they met that she would be happy being a normal human . As Stanum fully
turns to tin and is unable to move , Zelena takes the box containing the Crystal Heart and leaves while telling Stanum that perhaps Dorothy will meet Stanum and
free him . Modern works ( edit ) This article gives self - sourcing examples without describing their significance in the context of the article . Please help
improve this article by adding citations to reliable sources that describe the examples ' significance , and by removing less pertinent examples . Unsourced or
poorly sourced material may be challenged or removed . ( November 2017 ) ( Learn how and when to remove this template message ) The song `` Country Robot / A
Letter to Dorothy '' by The Incredible Moses Leroy is written from the Tin Man 's perspective ; it includes the lyrics `` You gave me oil , I was a rusty load /
You even helped me find my heart . ''
</item 18>

<item 19>
Tin Woodman
2002 ) Once Upon a Time ( since 2011 ) The Wiz Live ! ( 2015 ) Lost In Oz ( 2015 ) Emerald City ( 2017 ) Dorothy and the Wizard of Oz ( 2017 ) Comics Queer
Visitors from the Marvelous Land of Oz ( 1904 -- 05 ) Adventures in Oz ( 1986 -- 92 ) The Enchanted Apples of Oz ( 1986 ) Oz Squad ( 1991 ) Lost Girls ( 1991 --
92 ) Oz ( 1994 ) Dorothy of Oz ( 2006 ) The Wonderful Wizard of Oz ( 2009 ) Video games The Wizard of Oz ( 1993 ) The Wizard of Oz : Beyond the Yellow Brick
Road ( 2008 ) Emerald City Confidential ( 2009 ) Parodies The Wozard of Iz Os Trapalhões eo Mágico de Oróz The Wonderful Wizard of Ha 's Wizard of Odd
Reimagining The Wizard of Mars ( 1965 ) Hunter ( 1973 ) Zardoz ( 1974 ) Oz ( 1976 ) The Number of the Beast ( 1980 ) A Barnstormer in Oz ( 1982 ) The Wizard of
A.I.D.S.
</item 19>

<item 20>
Tin Woodman
We get to know the Tin Man 's father and the creators of the Scarecrow and learn more about Munchkinland . Jump up ^ Zoe Beery , `` The Tin Man of Oz Gets a
Refit in ' The Woodsman ' '' , The Village Voice , May 24 , 2016 . Jump up ^ Ranjit S. Dighe , ed . The Historian 's Wizard of Oz : Reading L. Frank Baum 's
Classic as a Political and Monetary Allegory ( 2002 ) Jump up ^ Archie Green , Tin Men ( 2006 ) Jump up ^ Gretchen Ritter , `` Silver slippers and a golden cap
: L. Frank Baum 's The Wonderful Wizard of Oz and historical memory in American politics '' Journal of American Studies ( August 1997 ) vol. 31 , no . 2 , 171 -
203 . Jump up ^ Swartz , Oz p 34 Clanton , Gene . Populism : The Humane Preference in America , 1890 - 1900 ( 1991 ) Culver , Stuart . `` Growing Up in Oz . ''
</item 20>
=== END ITEM id=f2f644c21d50bd12 ===

=== ITEM id=b62bdc1af4e63ea0 ===
Gold sentences and facts:
Sentence 0: The formation of ATP from ADP and P is energetically unfavorable and would normally proceed in the reverse direction . In order to drive this reaction forward , ATPase couples ATP synthesis during cellular respiration to an electrochemical gradient created by the difference in proton ( H ) concentration across the mitochondrial membrane in eukaryotes or the plasma membrane in bacteria . During photosynthesis in plants , ATP is synthesized by ATPase using a proton gradient created in the thylakoid lumen through the thylakoid membrane and into the chloroplast stroma .
  Fact 0.0: The formation of ATP from ADP and P is energetically unfavorable.
  Fact 0.1: The formation of ATP from ADP and P would normally proceed in the reverse direction.
  Fact 0.2: ATPase couples ATP synthesis during cellular respiration to an electrochemical gradient in order to drive the reaction forward.
  Fact 0.3: The electrochemical gradient is created by the difference in proton (H) concentration across the mitochondrial membrane in eukaryotes.
  Fact 0.4: The electrochemical gradient is created by the difference in proton (H) concentration across the plasma membrane in bacteria.
  Fact 0.5: During photosynthesis in plants, ATP is synthesized by ATPase using a proton gradient.
  Fact 0.6: During photosynthesis in plants, the proton gradient is created in the thylakoid lumen through the thylakoid membrane.
  Fact 0.7: During photosynthesis in plants, the proton gradient passes into the chloroplast stroma.
Sentence 1: Located within the thylakoid membrane and the inner mitochondrial membrane , ATP synthase consists of two regions F and F. F causes rotation of F and is made of c - ring and subunits a , b , d , F6. F is made of α , β , γ , δ ( \ displaystyle \ alpha , \ beta , \ gamma , \ delta ) subunits . F has a water soluble par that can hydrolyze ATP . F on the other hand has mainly hydrophobic regions . F F creates a pathway for protons movement across the membrane .
  Fact 1.0: ATP synthase is located within the thylakoid membrane and the inner mitochondrial membrane.
  Fact 1.1: ATP synthase consists of two regions, F and F.
  Fact 1.2: The F region causes rotation of the F region.
  Fact 1.3: The F region is made of a c-ring and subunits a, b, d, and F6.
  Fact 1.4: The F region is made of alpha, beta, gamma, and delta subunits.
  Fact 1.5: The F region has a water soluble part that can hydrolyze ATP.
  Fact 1.6: The F region has mainly hydrophobic regions.
  Fact 1.7: The F and F regions together create a pathway for protons to move across the membrane.
Sentence 2: The crystal structure of the F showed alternating alpha and beta subunits ( 3 of each ) , arranged like segments of an orange around a rotating asymmetrical gamma subunit . According to the current model of ATP synthesis ( known as the alternating catalytic model ) , the transmembrane potential created by ( H+ ) proton cations supplied by the electron transport chain , drives the ( H+ ) proton cations from the intermembrane space through the membrane via the F region of ATP synthase . A portion of the F ( the ring of c - subunits ) rotates as the protons pass through the membrane . The c - ring is tightly attached to the asymmetric central stalk ( consisting primarily of the gamma subunit ) , causing it to rotate within the alpha beta of F causing the 3 catalytic nucleotide binding sites to go through a series of conformational changes that leads to ATP synthesis . The major F subunits are prevented from rotating in sympathy with the central stalk rotor by a peripheral stalk that joins the alpha beta to the non-rotating portion of F. The structure of the intact ATP synthase is currently known at low - resolution from electron cryo - microscopy ( cryo - EM ) studies of the complex . The cryo - EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F. Under the right conditions , the enzyme reaction can also be carried out in reverse , with ATP hydrolysis driving proton pumping across the membrane .
  Fact 2.0: The crystal structure of the F region showed alternating alpha and beta subunits, three of each.
  Fact 2.1: The alpha and beta subunits are arranged like segments of an orange around a rotating asymmetrical gamma subunit.
  Fact 2.2: The current model of ATP synthesis is known as the alternating catalytic model.
  Fact 2.3: In the alternating catalytic model, the transmembrane potential created by proton cations supplied by the electron transport chain drives proton cations from the intermembrane space through the membrane via the F region of ATP synthase.
  Fact 2.4: A portion of the F region, the ring of c-subunits, rotates as protons pass through the membrane.
  Fact 2.5: The c-ring is tightly attached to the asymmetric central stalk, which consists primarily of the gamma subunit.
  Fact 2.6: The c-ring causes the central stalk to rotate within the alpha and beta subunits of F.
  Fact 2.7: The rotation causes the 3 catalytic nucleotide binding sites to go through a series of conformational changes that leads to ATP synthesis.
  Fact 2.8: The major F subunits are prevented from rotating in sympathy with the central stalk rotor by a peripheral stalk.
  Fact 2.9: The peripheral stalk joins the alpha and beta subunits to the non-rotating portion of F.
  Fact 2.10: The structure of the intact ATP synthase is currently known at low resolution from electron cryo-microscopy (cryo-EM) studies of the complex.
  Fact 2.11: The cryo-EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F.
  Fact 2.12: Under the right conditions, the enzyme reaction can also be carried out in reverse.
  Fact 2.13: In reverse, ATP hydrolysis drives proton pumping across the membrane.

Retrieved items:
<item 1>
Cellular respiration
The NADH pulls the enzyme 's electrons to send through the electron transport chain . The electron transport chain pulls H ions through the chain . From the
electron transport chain , the released hydrogen ions make ADP for an end result of 32 ATP . O attracts itself to the left over electron to make water . Lastly
, ATP leaves through the ATP channel and out of the mitochondria . Main article : Glycolysis Glycolysis is a metabolic pathway that takes place in the cytosol
of cells in all living organisms . This pathway can function with or without the presence of oxygen . In humans , aerobic conditions produce pyruvate and
anaerobic conditions produce lactate . In aerobic conditions , the process converts one molecule of glucose into two molecules of pyruvate ( pyruvic acid ) ,
generating energy in the form of two net molecules of ATP . Four molecules of ATP per glucose are actually produced , however , two are consumed as part of the
preparatory phase . The initial phosphorylation of glucose is required to increase the reactivity ( decrease its stability ) in order for the molecule to be
cleaved into two pyruvate molecules by the enzyme aldolase .
</item 1>

<item 2>
ATP synthase is a rotary molecular machine in mitochondrial and thylakoid membranes. Its membrane-embedded F₀ region conducts protons, rotating a c-ring and
central γ-stalk; the soluble F₁ region contains alternating α and β subunits, with three catalytic β sites. Rotation drives β sites through loose, tight, and
open conformations, enabling ADP and phosphate to form and release ATP. A peripheral stalk prevents the catalytic head from rotating. The process can reverse,
</item 2>

<item 3>
The cited studies examine ATP synthase evolution, including gene duplication, changes in H⁺/ATP coupling, and reversals between ATPase and synthase functions.
Other work investigates catalytic-site charged residues in *E. coli*, yeast mitochondrial enzyme assembly and function, and the rotary mechanism and
architecture of F-type ATP synthases. Structural studies report bovine mitochondrial F₁-ATPase at 2.8 Å resolution and its central stalk at 2.4 Å.
</item 3>

<item 4>
ATP synthase
Depiction of ATP synthase using the chemiosmotic proton gradient to power ATP synthesis through oxidative phosphorylation . In the 1960s through the 1970s ,
Paul Boyer , a UCLA Professor , developed the binding change , or flip - flop , mechanism theory , which postulated that ATP synthesis is dependent on a
conformational change in ATP synthase generated by rotation of the gamma subunit . The research group of John E. Walker , then at the MRC Laboratory of
Molecular Biology in Cambridge , crystallized the F catalytic - domain of ATP synthase . The structure , at the time the largest asymmetric protein structure
known , indicated that Boyer 's rotary - catalysis model was , in essence , correct . For elucidating this , Boyer and Walker shared half of the 1997 Nobel
Prize in Chemistry . The crystal structure of the F showed alternating alpha and beta subunits ( 3 of each ) , arranged like segments of an orange around a
rotating asymmetrical gamma subunit .
</item 4>

<item 5>
ATP synthase
According to the current model of ATP synthesis ( known as the alternating catalytic model ) , the transmembrane potential created by ( H+ ) proton cations
supplied by the electron transport chain , drives the ( H+ ) proton cations from the intermembrane space through the membrane via the F region of ATP synthase .
A portion of the F ( the ring of c - subunits ) rotates as the protons pass through the membrane . The c - ring is tightly attached to the asymmetric central
stalk ( consisting primarily of the gamma subunit ) , causing it to rotate within the alpha beta of F causing the 3 catalytic nucleotide binding sites to go
through a series of conformational changes that leads to ATP synthesis . The major F subunits are prevented from rotating in sympathy with the central stalk
rotor by a peripheral stalk that joins the alpha beta to the non-rotating portion of F. The structure of the intact ATP synthase is currently known at low -
resolution from electron cryo - microscopy ( cryo - EM ) studies of the complex .
</item 5>

<item 6>
ATP synthase
The overall reaction catalyzed by ATP synthase is : ADP + P + H ⇌ ATP + H O + H The formation of ATP from ADP and P is energetically unfavorable and would
normally proceed in the reverse direction . In order to drive this reaction forward , ATPase couples ATP synthesis during cellular respiration to an
electrochemical gradient created by the difference in proton ( H ) concentration across the mitochondrial membrane in eukaryotes or the plasma membrane in
bacteria . During photosynthesis in plants , ATP is synthesized by ATPase using a proton gradient created in the thylakoid lumen through the thylakoid membrane
and into the chloroplast stroma . ATP synthase consists of two main subunits , F and F , which has a rotational motor mechanism allowing for ATP production .
Because of its rotating subunit ATP Synthase is a molecular machine .
</item 6>

<item 7>
ATP synthase is reversible: fermenting bacteria can hydrolyze ATP to create a proton gradient that powers flagella and nutrient transport, while respiring
bacteria use the electron-transport-chain proton motive force to make ATP through oxidative phosphorylation. In mitochondria, the enzyme sits in the inner
membrane, with its F₁ part facing the matrix. It likely evolved early through the association of two independent modules, and its structure and activity are
conserved across life.
</item 7>

<item 8>
ATP synthase
Chloroplast Electron transfer chain Flavoprotein Mitochondrion Oxidative phosphorylation P - ATPase Proton pump Rotating locomotion in living systems
Transmembrane ATPase V - ATPase References ( edit ) Jump up ^ Okuno D , Iino R , Noji H ( April 2011 ) . `` Rotation and structure of FOF1 - ATP synthase '' .
Journal of Biochemistry . 149 ( 6 ) : 655 -- 64 . doi : 10.1093 / jb / mvr049 . PMID 21524994 . Jump up ^ Junge W , Nelson N ( June 2015 ) . `` ATP synthase ''
. Annual Review of Biochemistry . 84 : 631 -- 57 . doi : 10.1146 / annurev - biochem - 060614 - 034124 . PMID 25839341 . Jump up ^ Kagawa Y , Racker E ( May
1966 ) . `` Partial resolution of the enzymes catalyzing oxidative phosphorylation. 8 .
</item 8>

<item 9>
ATP synthase is a conserved, reversible rotary enzyme: proton flow through membrane-embedded F₀ rotates a c-ring and central stalk, driving F₁’s three catalytic
β sites through conformations that synthesize ATP; ATP hydrolysis can instead generate a proton gradient. It functions in mitochondria, bacteria and
chloroplasts. Research covers its evolution, assembly, structure, catalytic residues, oligomycin sensitivity and rotary mechanism, including high-resolution
bovine structures. The material also
</item 9>

<item 10>
ATP synthase couples proton flow through membrane-embedded Fo to ATP production from ADP and phosphate in F1. Fo is water-insoluble, with an eight-subunit
transmembrane region: a, b, c and, in humans, d, e, f, g, F6 and A6L. Protonation and deprotonation rotate its c-ring, driving the motor. In F1, γ, δ and ε
participate in rotation; γ changes β sub
</item 10>

<item 11>
The excerpt lists topics related to ATP synthase, including its rotary mechanism, electron-transfer chains, oxidative phosphorylation, proton pumps, and roles
in chloroplasts and mitochondria. References include studies on F₀F₁-ATP synthase structure and rotation (2011), a biochemical review (2015), and a 1966 paper
on oxidative-phosphorylation enzymes.
</item 11>

<item 12>
ATP synthase
This may have evolved to carry out the reverse reaction and act as an ATP synthase . In different species ( edit ) E coli ( edit ) E. coli ATP synthase is the
simplest known form of ATP synthase , with 8 different subunit types . Yeast ( edit ) Yeast ATP synthase is one of the best - studied eukaryotic ATP synthases ;
and five F , eight F subunits , and seven associated proteins have been identified . Most of these proteins have homologues in other eukaryotes . Plant ( edit )
In plants , ATP synthase is also present in chloroplasts ( CF F - ATP synthase ) . The enzyme is integrated into thylakoid membrane ; the CF - part sticks into
stroma , where dark reactions of photosynthesis ( also called the light - independent reactions or the Calvin cycle ) and ATP synthesis take place . The overall
structure and the catalytic mechanism of the chloroplast ATP synthase are almost the same as those of the mitochondrial enzyme . However , in chloroplasts , the
proton motive force is generated not by respiratory electron transport chain but by primary photosynthetic proteins .
</item 12>

<item 13>
ATP synthase
Large - enough quantities of ATP cause it to create a transmembrane proton gradient , this is used by fermenting bacteria that do not have an electron transport
chain , but rather hydrolyze ATP to make a proton gradient , which they use to drive flagella and the transport of nutrients into the cell . In respiring
bacteria under physiological conditions , ATP synthase , in general , runs in the opposite direction , creating ATP while using the proton motive force created
by the electron transport chain as a source of energy . The overall process of creating energy in this fashion is termed oxidative phosphorylation . The same
process takes place in the mitochondria , where ATP synthase is located in the inner mitochondrial membrane and the F - part projects into mitochondrial matrix
. The consumption of ATP by ATP - synthase pumps proton cations into the matrix . Evolution ( edit ) The evolution of ATP synthase is thought to have been
modular whereby two functionally independent subunits became associated and gained new functionality . This association appears to have occurred early in
evolutionary history , because essentially the same structure and activity of ATP synthase enzymes are present in all kingdoms of life .
</item 13>

<item 14>
Cellular respiration
The electrons are finally transferred to exogenous oxygen and , with the addition of two protons , water is formed . Efficiency of ATP production The table
below describes the reactions involved when one glucose molecule is fully oxidized into carbon dioxide . It is assumed that all the reduced coenzymes are
oxidized by the electron transport chain and used for oxidative phosphorylation . Step coenzyme yield ATP yield Source of ATP Glycolysis preparatory phase − 2
Phosphorylation of glucose and fructose 6 - phosphate uses two ATP from the cytoplasm .
</item 14>

<item 15>
ATP synthase
ATP synthase - wikipedia ATP synthase Jump to : navigation , search ATP Synthase Molecular model of ATP synthase determined by X-ray crystallography . Stator is
not shown here . Identifiers EC number 3.6. 3.14 CAS number 9000 - 83 - 3 Databases IntEnz IntEnz view BRENDA BRENDA entry ExPASy NiceZyme view KEGG KEGG entry
MetaCyc metabolic pathway PRIAM profile PDB structures RCSB PDB PDBe PDBsum Gene Ontology AmiGO / QuickGO ( show ) Search PMC articles PubMed articles NCBI
proteins ATP synthase is an enzyme that creates the energy storage molecule adenosine triphosphate ( ATP ) . ATP is the most commonly used `` energy currency ''
of cells for most organisms . It is formed from adenosine diphosphate ( ADP ) and inorganic phosphate ( P ) .
</item 15>

<item 16>
ATP synthase is an enzyme that produces adenosine triphosphate (ATP) from adenosine diphosphate (ADP) and inorganic phosphate. ATP serves as the primary
energy-storage and transfer molecule—the “energy currency”—in most organisms.
</item 16>

<item 17>
ATP synthases are proton- or sodium-translocating F-, V-, and A-type ATPases, listed in the OPM database and classified among membrane transport ion pumps (TC
3A2–3A3). The 1997 Nobel Prize in Chemistry recognized Paul Boyer and John Walker for explaining ATP synthesis and Jens Skou for discovering Na⁺/K⁺-ATPase.
Related resources include an ATP synthesis animation and David Goodsell’s “ATP Synth
</item 17>

<item 18>
ATP synthase
The cryo - EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F. Under the right
conditions , the enzyme reaction can also be carried out in reverse , with ATP hydrolysis driving proton pumping across the membrane . The binding change
mechanism involves the active site of a β subunit 's cycling between three states . In the `` loose '' state , ADP and phosphate enter the active site ; in the
adjacent diagram , this is shown in pink . The enzyme then undergoes a change in shape and forces these molecules together , with the active site in the
resulting `` tight '' state ( shown in red ) binding the newly produced ATP molecule with very high affinity . Finally , the active site cycles back to the open
state ( orange ) , releasing ATP and binding more ADP and phosphate , ready for the next cycle of ATP production . Physiological role ( edit ) Like other
enzymes , the activity of F F ATP synthase is reversible .
</item 18>

<item 19>
ATP synthase catalyzes ADP + phosphate → ATP, an energetically unfavorable reaction driven by a proton gradient across membranes. In mitochondria and bacteria,
respiration generates the gradient; in chloroplasts, photosynthetic proteins drive proton flow from the thylakoid lumen into the stroma. The enzyme’s F₀ and F₁
subunits form a rotating molecular motor. Its structure and mechanism are broadly conserved: E. coli has a comparatively simple form, while
</item 19>

<item 20>
ATP synthase
A. 2 ) H ( F - type ) H transporting , mitochondrial : ATP5A1 ATP5B ATP5C1 ATP5C2 ATP5D ATP5E ATP5F1 ATP5G1 ATP5G2 ATP5G3 ATP5H ATP5I ATP5J ATP5J2 ATP5L ATP5L2
ATP5O ATP5S H ( V - type ) H transporting , lysosomal : ATP6AP1 ATP6AP2 ATP6V1A ATP6V1B1 ATP6V1B2 ATP6V1C1 ATP6V1C2 ATP6V1D ATP6V1E1 ATP6V1E2 ATP6V1F ATP6V1G1
ATP6V1G2 ATP6V1G3 ATP6V1H ATP6V0A1 ATP6V0A2 ATP6V0A4 ATP6V0B ATP6V0C ATP6V0D1 ATP6V0D2 ATP6V0E ATP6V0E1 TCIRG1 A-ATPase found in Archea P - type ATPase ( 3. A.
</item 20>
=== END ITEM id=b62bdc1af4e63ea0 ===
